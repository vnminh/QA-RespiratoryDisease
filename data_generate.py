import json
import re
import math
from typing import List, Dict, Any, Optional
from collections import Counter
import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class DataGenerator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        chunk_size: int = 1000,
        min_chunk_size: int = 200,
        eval_threshold: float = 0.6,
        llm_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        """
        Initialize DataGenerator.

        Args:
            api_key: OpenAI API key (if None, will use OPENAI_API_KEY env var)
            model: LLM model to use
            chunk_size: Target size for each chunk (in characters)
            min_chunk_size: Minimum chunk size to avoid tiny chunks
            eval_threshold: Threshold score to keep generated questions
            llm_weight: Weight for LLM evaluation (default 0.7)
            bm25_weight: Weight for BM25 evaluation (default 0.3)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.chunk_size = chunk_size
        self.min_chunk_size = min_chunk_size
        self.eval_threshold = eval_threshold
        self.llm_weight = llm_weight
        self.bm25_weight = bm25_weight

        if OpenAI is None:
            raise ImportError("Please install openai: pip install openai")

        self.client = OpenAI(api_key=self.api_key)

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences without breaking mid-sentence."""
        sentence_endings = r'(?<=[.!?。])\s+'
        sentences = re.split(sentence_endings, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into chunks without splitting sentences."""
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk and len(current_chunk) >= self.min_chunk_size:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            if len(current_chunk) < self.min_chunk_size and chunks:
                chunks[-1] += " " + current_chunk
            else:
                chunks.append(current_chunk.strip())

        return chunks

    def _generate_questions_from_chunk(self, chunk: str) -> List[Dict[str, str]]:
        """
        Generate 3-5 non-overlapping questions from a chunk using LLM.
        Uses function calling to force structured output.
        """
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_questions",
                    "description": "Submit generated questions from the text chunk",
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
                                            "description": "The generated question"
                                        },
                                        "topic": {
                                            "type": "string",
                                            "description": "Keyword for the topic of the question"
                                        },
                                        "answer": {
                                            "type": "string",
                                            "description": "Answer inferred from the chunk, or 'not given' if not available"
                                        },
                                        "citation": {
                                            "type": "string",
                                            "description": "Extracted sentences from the chunk that support the answer"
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

        prompt = f"""Based on the following text chunk, generate 3-5 non-overlapping questions.
Each question should cover a different aspect of the content.

For each question, provide:
1. question: A clear, specific question
2. topic: A keyword describing the topic
3. answer: The answer based on the chunk, or "not given" if the chunk doesn't contain enough information
4. citation: The exact sentences from the chunk that support your answer

Text chunk:
{chunk}

Generate diverse questions covering different information in the chunk."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that generates educational questions from text. Always respond using the submit_questions function."},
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
        """Calculate BM25 score between query and document."""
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
        """Evaluate answer quality using LLM."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "submit_evaluation",
                    "description": "Submit the evaluation score",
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

        prompt = f"""Evaluate the quality of the following question-answer pair based on the source chunk.

Source chunk:
{chunk}

Question: {question}
Answer: {answer}
Citation: {citation}

Evaluate based on:
1. Is the answer accurate based on the chunk?
2. Is the citation properly extracted from the chunk?
3. Is the question meaningful and clear?
4. Does the answer fully address the question?

Provide a score from 0.0 to 1.0."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator. Use the submit_evaluation function to provide your score."},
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
        """
        Evaluate question quality using hybrid approach (LLM + BM25).

        Args:
            qa: Question-answer dict with question, topic, answer, citation
            chunk: Source chunk

        Returns:
            Combined score (0.0 to 1.0)
        """
        question = qa.get("question", "")
        answer = qa.get("answer", "")
        citation = qa.get("citation", "")

        if answer.lower() == "not given":
            return 0.0

        llm_score = self._evaluate_with_llm(question, answer, citation, chunk)
        bm25_score = self._calculate_bm25_score(citation, chunk)

        combined_score = (self.llm_weight * llm_score) + (self.bm25_weight * bm25_score)

        return combined_score

    def generate(self, preprocessed_file_path: str, output_path: str = "./Data/generated_data.json") -> List[Dict[str, Any]]:
        """
        Generate question-answer pairs from preprocessed file.

        Args:
            preprocessed_file_path: Path to preprocessed text file
            output_path: Path to save generated data

        Returns:
            List of approved question-answer dictionaries
        """
        print(f"[INFO] Reading preprocessed file: {preprocessed_file_path}")
        with open(preprocessed_file_path, 'r', encoding='utf-8') as f:
            text = f.read()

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


if __name__ == "__main__":
    generator = DataGenerator(
        chunk_size=1000,
        eval_threshold=0.6,
        llm_weight=0.7,
        bm25_weight=0.3
    )

    results = generator.generate("./Data/processed_0.txt")
    print(f"Generated {len(results)} question-answer pairs")
