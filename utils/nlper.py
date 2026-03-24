import re
import string
from collections import Counter
from typing import List, Optional, Dict
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from pyvi import ViTokenizer, ViUtils
import unicodedata


class NLPer:
    def __init__(self):
        self.raw_data = None
        self.processed_data = None
        self.tokens = []
        self.stopwords_file = r'vietnamese-stopwords-dash.txt'
        self.typo_dict: Dict[str, str] = {
            # Common Vietnamese typos without diacritics
            'benh': 'bệnh', 'viem': 'viêm', 'phoi': 'phổi',
            'cum': 'cúm', 'sot': 'sốt', 'dau': 'đau',
            'thuoc': 'thuốc', 'bac si': 'bác sĩ', 'benh nhan': 'bệnh nhân',
            'trieu chung': 'triệu chứng', 'dieu tri': 'điều trị',
            'phong ngua': 'phòng ngừa', 'vi khuan': 'vi khuẩn',
            'nhiem trung': 'nhiễm trùng', 'ho hap': 'hô hấp',
            'duong ho hap': 'đường hô hấp', 'phe quan': 'phế quản',
            'tieu phe quan': 'tiểu phế quản', 'thanh quan': 'thanh quản',
            'mui': 'mũi', 'hong': 'họng', 'ho': 'ho',
            'kho tho': 'khó thở', 'met moi': 'mệt mỏi',
            'virus': 'virus', 'vi rut': 'virus',
            # Telex typos
            'aa': 'â', 'aw': 'ă', 'ee': 'ê', 'oo': 'ô',
            'ow': 'ơ', 'uw': 'ư', 'dd': 'đ',
        }

        # Tone mark position corrections
        self.tone_corrections = [
            ('òa', 'oà'), ('óa', 'oá'), ('ỏa', 'oả'), ('õa', 'oã'), ('ọa', 'oạ'),
            ('òe', 'oè'), ('óe', 'oé'), ('ỏe', 'oẻ'), ('õe', 'oẽ'), ('ọe', 'oẹ'),
            ('ùy', 'uỳ'), ('úy', 'uý'), ('ủy', 'uỷ'), ('ũy', 'uỹ'), ('ụy', 'uỵ'),
        ]

    def read_data(self, data_path) -> str:
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                self.raw_data = f.read()
            print(f"[DEBUG] read file")
            return self.raw_data
        except FileNotFoundError:
            print(f"[ERROR] File not found at {data_path}")
            return ""
        except Exception as e:
            print(f"[ERROR] reading file: {str(e)}")
            return ""

    def lowercase(self, text: Optional[str] = None) -> str:
        if text is None:
            text = self.raw_data
        if text:
            result = text.lower()
            print(f"[DEBUG] FINISHED LOWERCASE")
            return result
        return ""

    def remove_punctuation(self, text: str) -> str:
        punctuation = string.punctuation + '""''…–—'
        translator = str.maketrans('', '', punctuation)
        result = text.translate(translator)
        print(f"[DEBUG] FINISHED REMOVE PUNCTUATION")
        return result

    def mask_phone_and_url(self, text: str) -> str:
        url_pattern = r'https?://[^\s]+|www\.[^\s]+|[a-zA-Z0-9][-a-zA-Z0-9]*[\.@][a-zA-Z]{2,}(?:/[^\s]*)?'
        text = re.sub(url_pattern, '', text, flags=re.IGNORECASE)

        phone_pattern = r'0\d{9,10}|0\d{2,4}[\s\-\.]\d{3,4}[\s\-\.]\d{3,4}|0\d{2,4}[\s\-\.]\d{3,4}[\s\-\.]\d{1}[\s\-\.]\d{3,4}'
        text = re.sub(phone_pattern, '', text)

        print(f"[DEBUG] FINISHED MASK PHONE AND URL")
        return text

    def standardize_text(self, text: str) -> str:
        text = unicodedata.normalize('NFC', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        print(f"[DEBUG] FINISHED STANDARDIZE TEXT")

        return text

    def correct_vietnamese_typos(self, text: str) -> str:
        corrected_text = text
        try:
            corrected_bytes = ViUtils.add_accents(corrected_text)
            if isinstance(corrected_bytes, bytes):
                corrected_text = corrected_bytes.decode('utf-8')
            else:
                corrected_text = str(corrected_bytes)
        except Exception as e:
            print(f"[WARNING] pyvi add_accents failed: {e}")

        for typo, correct in self.typo_dict.items():
            corrected_text = re.sub(
                r'\b' + re.escape(typo) + r'\b',
                correct,
                corrected_text,
                flags=re.IGNORECASE
            )

        for wrong, correct in self.tone_corrections:
            corrected_text = corrected_text.replace(wrong, correct)

        print(f"[DEBUG] FINISHED VIETNAMESE TYPO CORRECTION")
        return corrected_text

    def tokenize(self, text: str) -> List[str]:
        tokenized_text = ViTokenizer.tokenize(text)
        tokens = tokenized_text.split()
        print(f"[DEBUG] FINISHED TOKENIZE")
        return tokens

    def load_stopword(self):
        self.stopwords = set()
        with open(self.stopwords_file, 'r') as inp:
            self.stopwords.union([word for word in inp.readlines()])
        print('[DEBUG] Load stopwords')

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        self.load_stopword()
        filtered_tokens = [token for token in tokens if token.lower() not in self.stopwords]
        print(f"[DEBUG] FINISHED REMOVE STOP WORDS")
        return filtered_tokens

    def preprocess(self, raw_data_path, processed_data_path) -> List[str]:
        text = self.read_data(raw_data_path)
        if not text:
            return []
        text = self.lowercase(text)
        text = self.mask_phone_and_url(text)
        text = self.remove_punctuation(text)
        text = self.standardize_text(text)
        text = self.correct_vietnamese_typos(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        self.tokens = tokens
        self.processed_data = ' '.join(tokens)
        with open(processed_data_path, 'w') as out:
            out.write(self.processed_data)
        return self.tokens

    def get_word_frequency(self, top_n: int = 20) -> pd.DataFrame:
        if not self.tokens:
            print("Run preprocess() first.")
            return pd.DataFrame()
        word_counts = Counter(self.tokens)
        top_words = word_counts.most_common(top_n)
        df = pd.DataFrame(top_words, columns=['Word', 'Frequency'])
        return df

    def plot_statiscal(self, top_n:int = 20, max_words:int=100, figsize: tuple[int,int] = (24, 12), save_path:str|None = None):
        if not self.tokens:
            print("Run preprocess() first.")
            return
        df = self.get_word_frequency(top_n)
        fig, axes = plt.subplots(1,2, figsize=figsize, constrained_layout=True)
        axes[0].bar(range(len(df)), df['Frequency'], color='steelblue', edgecolor='black')
        axes[0].set_xlabel('Words', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Top {top_n} Most Frequent Words', fontsize=14, fontweight='bold')
        axes[0].set_xticks(range(len(df)), df['Word'], rotation=45, ha='right')
        axes[0].grid(axis='y', alpha=0.3)
        # Word cloud
        word_counts = Counter(self.tokens)
        freq_dict = dict(word_counts.most_common(max_words))
        wordcloud = WordCloud(
            width=1200,
            height=800,
            background_color="white",
            colormap='viridis',
            max_words=max_words,
            relative_scaling=0.5,
            min_font_size=10
        ).generate_from_frequencies(freq_dict)
        axes[1].imshow(wordcloud, interpolation='bilinear')
        axes[1].axis('off')
        axes[1].set_title('Word Cloud', fontsize=16, fontweight='bold', pad=20)
        if save_path is not None:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        

if __name__ == "__main__":

    import ssl
    context = ssl.SSLContext(ssl.PROTOCOL_TLSv1_2)
    context.set_ciphers('DEFAULT@SECLEVEL=1')
    nlper = NLPer()
    DATA = './Data'
    for id in [0,1]:
        file_raw = f'{DATA}/raw_{id}.txt'
        file_processed = f'{DATA}/processed_{id}.txt'
        image = f'{DATA}/statiscal_{id}.png'

        nlper.preprocess(file_raw, file_processed)
        nlper.plot_statiscal(save_path=image)
