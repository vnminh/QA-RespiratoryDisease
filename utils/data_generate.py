import json
import re
import math
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
import os

import numpy as np

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    AutoModel = None
    AutoTokenizer = None

try:
    import torch
except ImportError:
    torch = None

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, PointStruct, VectorParams
except ImportError:
    QdrantClient = None
    Distance = None
    PointStruct = None
    VectorParams = None


class DataGenerator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        chunk_size: int = 4000,
        chunk_overlap: int = 1000,
        min_chunk_size: int = 200,
        eval_threshold: float = 0.6,
        llm_weight: float = 0.7,
        bm25_weight: float = 0.3,
        filtering_bm25_threshold: float = 0.5,
        embedding_model: str = "vinai/phobert-base"
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
        self.min_chunk_size = min_chunk_size
        self.eval_threshold = eval_threshold
        self.llm_weight = llm_weight
        self.bm25_weight = bm25_weight
        self.filtering_bm25_threshold = filtering_bm25_threshold
        self.embedding_model_name = embedding_model
        self.embedding_tokenizer = None
        self.embedding_model = None
        self.embedding_device = "cpu"

        if OpenAI is None:
            raise ImportError("Please install openai: pip install openai")

        self.client = OpenAI(api_key=self.api_key)

    def _ensure_embedding_model_loaded(self) -> None:
        if self.embedding_model is not None and self.embedding_tokenizer is not None:
            return

        if AutoTokenizer is None or AutoModel is None or torch is None:
            raise ImportError(
                "PhoBERT embedding dependencies are missing. Install: pip install transformers torch"
            )

        self.embedding_tokenizer = AutoTokenizer.from_pretrained(self.embedding_model_name)
        self.embedding_model = AutoModel.from_pretrained(self.embedding_model_name)
        self.embedding_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_model.to(self.embedding_device)
        self.embedding_model.eval()

    def _split_into_sentences(self, text: str) -> List[str]:
        sentence_endings = r'(?<=[.!?。])\s+'
        sentences = re.split(sentence_endings, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _split_into_chunks(self, text: str) -> List[str]:
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []

        chunks = []
        start_idx = 0

        while start_idx < len(sentences):
            current_sentences = []
            current_len = 0
            i = start_idx

            while i < len(sentences):
                sentence = sentences[i]
                added_len = len(sentence) + (1 if current_sentences else 0)

                if current_sentences and current_len + added_len > self.chunk_size:
                    break

                current_sentences.append(sentence)
                current_len += added_len
                i += 1

                # Keep at least one sentence per chunk, even if it is longer than chunk_size.
                if len(current_sentences) == 1 and current_len >= self.chunk_size:
                    break

            if not current_sentences:
                break

            current_chunk = " ".join(current_sentences).strip()
            if len(current_chunk) < self.min_chunk_size and chunks:
                chunks[-1] = (chunks[-1] + " " + current_chunk).strip()
            else:
                chunks.append(current_chunk)

            if i >= len(sentences):
                break

            overlap_len = 0
            overlap_count = 0
            while overlap_count < len(current_sentences) and overlap_len < self.chunk_overlap:
                overlap_count += 1
                overlap_len += len(current_sentences[-overlap_count])

            next_start = i - overlap_count
            if next_start <= start_idx:
                next_start = start_idx + 1
            start_idx = next_start

        return chunks

    def _extract_exact_substrings(self, text: str, segments: List[str]) -> List[str]:
        exact_segments = []
        search_start = 0

        for segment in segments:
            if not segment:
                continue

            idx = text.find(segment, search_start)
            if idx == -1:
                idx = text.find(segment)

            if idx == -1:
                continue

            exact_segment = text[idx: idx + len(segment)]
            exact_segments.append(exact_segment)
            search_start = idx + len(segment)

        return exact_segments

    def _filter_raw_data_with_llm(self, raw_text: str) -> Tuple[str, float, Dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_clean_segments",
                    "description": "Return only medically useful content from source text. Minor dialect and spelling correction is allowed.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "kept_segments": {
                                "type": "array",
                                "description": "Array of kept sentences/segments. You may minimally correct dialect and spelling, but do not change medical meaning or add new facts.",
                                "items": {"type": "string"},
                                "minItems": 1
                            },
                            "removed_types": {
                                "type": "array",
                                "description": "Kinds of removed noise (ads, header, footer, nav, unrelated)",
                                "items": {"type": "string"}
                            }
                        },
                        "required": ["kept_segments"]
                    }
                }
            }
        ]

        system_prompt = """You clean Vietnamese crawled web text for medical NLP.
Keep only useful medical content and remove noise like advertisement, menu, header/footer, social/share widgets, contact widgets, and legal boilerplate.

STRICT REQUIREMENT:
- You may make minimal corrections for dialect words and spelling mistakes in kept segments.
- Do not paraphrase, summarize, add new facts, or change medical meaning.
- Keep sentence order as in source and keep wording as close to source as possible.
- Use submit_clean_segments function."""

        user_prompt = f"""Clean the following crawled text. Return only useful medical content.

Source text:
{raw_text}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "submit_clean_segments"}}
            )
            tool_call = response.choices[0].message.tool_calls[0]
            result = json.loads(tool_call.function.arguments)
            kept_segments = result.get("kept_segments", [])

            if not kept_segments:
                return raw_text, 0.0, {
                    "removed_types": result.get("removed_types", []),
                    "fallback": "no_kept_segments"
                }

            filtered_text = "\n".join(kept_segments).strip()
            bm25_score = self._calculate_bm25_score(filtered_text, raw_text)

            if bm25_score < self.filtering_bm25_threshold:
                return raw_text, bm25_score, {
                    "removed_types": result.get("removed_types", []),
                    "fallback": "low_bm25"
                }

            return filtered_text, bm25_score, {
                "removed_types": result.get("removed_types", []),
                "fallback": None
            }
        except Exception as e:
            print(f"[ERROR] LLM filtering failed: {e}")
            return raw_text, 0.0, {"removed_types": [], "fallback": "llm_error"}

    def _summarize_chunk_for_embedding(self, chunk: str) -> Dict[str, str]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_chunk_summary",
                    "description": "Submit compact summary with topic and disease label.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string"},
                            "topic": {
                                "type": "string",
                                "enum": [
                                    "symptom",
                                    "cause",
                                    "treatment",
                                    "prevention",
                                    "complication",
                                    "risk_group",
                                    "diagnosis",
                                    "general information"
                                ]
                            },
                            "disease": {
                                "type": "string",
                                "description": "Disease name in Vietnamese or 'general information'"
                            }
                        },
                        "required": ["summary", "topic", "disease"]
                    }
                }
            }
        ]

        system_prompt = """You are a Vietnamese medical summarization assistant.
Summarize each chunk for retrieval embedding.
- Keep concise and factual.
- Label one primary topic.
- Identify disease if possible, else use 'general information'.
Return using submit_chunk_summary."""

        prompt = f"""Summarize this chunk in Vietnamese.

Requirements:
1) summary: 1-3 sentences, medically informative.
2) topic: one of symptom, cause, treatment, prevention, complication, risk_group, diagnosis, general information.
3) disease: disease name in Vietnamese if clear, otherwise 'general information'.

Chunk:
{chunk}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "submit_chunk_summary"}}
            )

            tool_call = response.choices[0].message.tool_calls[0]
            result = json.loads(tool_call.function.arguments)
            return {
                "summary": result.get("summary", ""),
                "topic": result.get("topic", "general information"),
                "disease": result.get("disease", "general information")
            }
        except Exception as e:
            print(f"[ERROR] Chunk summary failed: {e}")
            return {
                "summary": chunk[:300],
                "topic": "general information",
                "disease": "general information"
            }

    def _embed_text_with_phobert(self, text: str) -> List[float]:
        self._ensure_embedding_model_loaded()

        assert self.embedding_tokenizer is not None
        assert self.embedding_model is not None
        assert torch is not None

        inputs = self.embedding_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256
        )
        inputs = {k: v.to(self.embedding_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.embedding_model(**inputs)

        last_hidden = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        masked_hidden = last_hidden * attention_mask
        summed = masked_hidden.sum(dim=1)
        token_count = attention_mask.sum(dim=1).clamp(min=1)
        pooled = summed / token_count

        vector = pooled.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return vector.tolist()

    def build_summary_embeddings_for_qdrant(
        self,
        raw_file_path: str,
        collection_name: str,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if QdrantClient is None or PointStruct is None or VectorParams is None or Distance is None:
            raise ImportError("Please install qdrant-client: pip install qdrant-client")

        print(f"[INFO] Reading raw file for embedding pipeline: {raw_file_path}")
        with open(raw_file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        print("[INFO] Filtering raw crawled data with LLM...")
        filtered_text, filter_bm25, filter_meta = self._filter_raw_data_with_llm(raw_text)
        print(f"[INFO] Filter BM25 score: {filter_bm25:.3f} | fallback={filter_meta.get('fallback')}")

        print("[INFO] Splitting filtered content into chunks...")
        chunks = self._split_into_chunks(filtered_text)
        print(f"[INFO] Number of chunks for summary embedding: {len(chunks)}")

        if not chunks:
            return []

        records: List[Dict[str, Any]] = []
        vectors: List[List[float]] = []
        for idx, chunk in enumerate(chunks):
            summary_info = self._summarize_chunk_for_embedding(chunk)
            summary_text = summary_info.get("summary", "").strip() or chunk[:300]
            vector = self._embed_text_with_phobert(summary_text)

            record = {
                "chunk_id": idx,
                "chunk": chunk,
                "summary": summary_text,
                "topic": summary_info.get("topic", "general information"),
                "disease": summary_info.get("disease", "general information"),
            }
            records.append(record)
            vectors.append(vector)

        vector_size = len(vectors[0])
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

        collection_exists = client.collection_exists(collection_name)
        if not collection_exists:
            print(f"[INFO] Creating Qdrant collection: {collection_name} (size={vector_size})")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )

        points = []
        for record, vector in zip(records, vectors):
            id_key = f"{raw_file_path}::{record['chunk_id']}".encode("utf-8")
            point_id = int(hashlib.md5(id_key).hexdigest()[:12], 16)
            points.append(PointStruct(id=point_id, vector=vector, payload=record))

        client.upsert(collection_name=collection_name, points=points)
        print(f"[INFO] Upserted {len(points)} points to Qdrant collection: {collection_name}")

        return records

    def _generate_questions_from_chunk(self, chunk: str) -> List[Dict[str, str]]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_questions",
                    "description": "Submit generated questions about respiratory diseases. All content must be in Vietnamese.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "question": {
                                            "type": "string",
                                            "description": "The generated question in Vietnamese about respiratory diseases"
                                        },
                                        "topic": {
                                            "type": "string",
                                            "description": "Topic keyword (symptom, cause, treatment, prevention, complication, risk_group, diagnosis)"
                                        },
                                        "answer": {
                                            "type": "string",
                                            "description": "Answer in Vietnamese inferred from the chunk, or 'không có thông tin' if not available"
                                        },
                                        "citation": {
                                            "type": "string",
                                            "description": "Exact sentences extracted from the chunk that support the answer"
                                        }
                                    },
                                    "required": ["question", "topic", "answer", "citation"]
                                },
                                "minItems": 3,
                                "maxItems": 5
                            }
                        },
                        "required": ["questions"]
                    }
                }
            }
        ]

        system_prompt = """You are a Vietnamese medical expert specializing in respiratory diseases.
    Your task is to generate high-quality Q&A from the provided medical text chunk.

    IMPORTANT:
    - Generate question, answer in VIETNAMESE.
    - Answers must use a doctor-like tone: professional, clear, cautious, and practical.
    - Use only facts supported by the chunk; do not add outside medical claims.
    - Provide sufficient information to be clinically useful to a layperson.
    - Always use the submit_questions function to respond."""

        prompt = f"""Based on the following medical text chunk, generate 5 NON-OVERLAPPING questions.
Each question must cover a different aspect of the content.

For each question, provide:
1. question: A clear, specific question IN VIETNAMESE
2. topic: A keyword (e.g., symptom, cause, treatment, prevention, complication, risk_group, diagnosis)
3. answer: The answer based on the chunk IN VIETNAMESE, or "không có thông tin" if the chunk doesn't contain enough information
4. citation: Exact sentences extracted from the chunk that support the answer.

Answer writing requirements:
- Write in a doctor-like counseling style (ngôn ngữ bác sĩ tư vấn), not casual chat.
- Include enough detail: key medical point + actionable guidance + warning signs/when to seek medical care when relevant.
- Do not make absolute guarantees.
- If data is missing, clearly state "không có thông tin".

Text chunk:
{chunk}

Generate diverse questions covering: symptoms, causes, treatment, prevention, risk groups, diagnosis.
REMEMBER:
- question, answer, citation must be in VIETNAMESE.
- prioritize correctness and sufficiency over brevity."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "submit_questions"}}
            )

            tool_call = response.choices[0].message.tool_calls[0]
            result = json.loads(tool_call.function.arguments)
            return result.get("questions", [])

        except Exception as e:
            print(f"[ERROR] Failed to generate questions: {e}")
            return []

    def _calculate_bm25_score(
        self,
        query: str,
        document: str,
        k1: float = 1.5,
        b: float = 0.75,
        avg_doc_len: float = 500
    ) -> float:
        query_terms = query.lower().split()
        doc_terms = document.lower().split()
        doc_len = len(doc_terms)
        term_freq = Counter(doc_terms)

        score = 0.0
        for term in query_terms:
            if term in term_freq:
                tf = term_freq[term]
                idf = math.log((1 + 1) / (1 + 1) + 1)
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len))
                score += idf * (numerator / denominator)

        max_possible_score = len(query_terms) * math.log(2) * (k1 + 1) / (1 + k1 * (1 - b))
        normalized_score = score / max_possible_score if max_possible_score > 0 else 0

        return min(normalized_score, 1.0)

    def _evaluate_with_llm(self, question: str, answer: str, citation: str, chunk: str) -> float:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_evaluation",
                    "description": "Submit evaluation score for respiratory disease Q&A quality",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "score": {
                                "type": "number",
                                "description": "Score from 0.0 to 1.0",
                                "minimum": 0,
                                "maximum": 1
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief reasoning for the score"
                            }
                        },
                        "required": ["score", "reasoning"]
                    }
                }
            }
        ]

        system_prompt = """You are an expert evaluator for medical data quality about respiratory diseases.
Your task is to evaluate the accuracy and quality of question-answer pairs about:
- Respiratory tract infections (flu, sinusitis, pneumonia, bronchitis...)
- Symptoms, causes, treatment, and prevention of respiratory diseases

Use the submit_evaluation function to provide your evaluation score."""

        prompt = f"""Evaluate the quality of the following question-answer pair based on the source chunk about respiratory diseases.

Source chunk:
{chunk}

Question: {question}
Answer: {answer}
Citation: {citation}

Evaluation criteria:
1. Is the answer accurate based on the chunk?
2. Is the citation properly extracted from the chunk?
3. Is the question meaningful and clear from a medical perspective?
4. Does the answer fully address the question?
5. Are Vietnamese medical terms used correctly?
6. Does the answer sound like a doctor's counseling tone (professional, cautious, clear)?
7. Is the answer sufficiently informative (not too short, includes practical guidance if relevant)?

Provide a score from 0.0 to 1.0."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "submit_evaluation"}}
            )

            tool_call = response.choices[0].message.tool_calls[0]
            result = json.loads(tool_call.function.arguments)
            return float(result.get("score", 0))

        except Exception as e:
            print(f"[ERROR] LLM evaluation failed: {e}")
            return 0.0

    def _evaluate_question(self, qa: Dict[str, str], chunk: str) -> float:
        question = qa.get("question", "")
        answer = qa.get("answer", "")
        citation = qa.get("citation", "")

        if answer.lower() in ["not given", "không có thông tin"]:
            return 0.0

        llm_score = self._evaluate_with_llm(question, answer, citation, chunk)
        bm25_score = self._calculate_bm25_score(citation, chunk)

        combined_score = (self.llm_weight * llm_score) + (self.bm25_weight * bm25_score)

        return combined_score

    def generate(self, preprocessed_file_path: str, output_path: str = "./Data/generated_data.json") -> List[Dict[str, Any]]:
        print(f"[INFO] Reading preprocessed file: {preprocessed_file_path}")
        with open(preprocessed_file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f'[INFO] File length {len(text)}')
        print(f"[INFO] Splitting text into chunks...")
        chunks = self._split_into_chunks(text)
        print(f"[INFO] Created {len(chunks)} chunks")

        approved_questions = []

        for i, chunk in enumerate(chunks):
            print(f"[INFO] Processing chunk {i + 1}/{len(chunks)}...")

            questions = self._generate_questions_from_chunk(chunk)
            print(f"[INFO] Generated {len(questions)} questions from chunk {i + 1}")

            for qa in questions:
                score = self._evaluate_question(qa, chunk)
                print(f"[DEBUG] Question score: {score:.3f} - {qa.get('question', '')[:50]}...")

                if score >= self.eval_threshold:
                    qa["source_chunk_id"] = i
                    qa["eval_score"] = round(score, 3)
                    approved_questions.append(qa)
                    print(f"[INFO] Approved question with score {score:.3f}")
                else:
                    print(f"[INFO] Rejected question with score {score:.3f}")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        print(f"[INFO] Saving {len(approved_questions)} approved questions to {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(approved_questions, f, ensure_ascii=False, indent=2)

        return approved_questions


# if __name__ == "__main__":
#     generator = DataGenerator(
#         chunk_size=1000,
#         eval_threshold=0.6,
#         llm_weight=0.7,
#         bm25_weight=0.3
#     )

#     results = generator.generate("./Data/processed_0.txt")
#     print(f"Generated {len(results)} question-answer pairs")
