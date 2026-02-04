import re
import string
from collections import Counter
from typing import List, Optional
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from pyvi import ViTokenizer
import unicodedata


class NLPer:
    def __init__(self):
        self.raw_data = None
        self.processed_data = None
        self.tokens = []
        self.stopwords_file = r'vietnamese-stopwords-dash.txt'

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

    def standardize_text(self, text: str) -> str:
        text = unicodedata.normalize('NFC', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        print(f"[DEBUG] FINISHED STANDARDIZE TEXT")

        return text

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
        text = self.remove_punctuation(text)
        text = self.standardize_text(text)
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
        

# if __name__ == "__main__":
#     nlper = NLPer(data_path='./RawData/domain_raw_1.txt')
#     tokens = nlper.preprocess()
#     nlper.plot_statiscal(top_n=20,max_words=100, saved = True)
