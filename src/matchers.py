from typing import List
import numpy as np
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# fuzzy matching using max
class RapidFuzzMatcher:
    def __init__(self, names_norm: List[str]):
        self.names_norm = names_norm

    def score(self, query_norm: str) -> np.ndarray:
        arr_sort = process.cdist([query_norm], self.names_norm, scorer=fuzz.token_sort_ratio)[0]
        arr_set = process.cdist([query_norm], self.names_norm, scorer=fuzz.token_set_ratio)[0]
        arr = np.maximum(arr_sort, arr_set)
        return np.array(arr, dtype=float) / 100.0

# TF-IDF (1–2 grams) cosine similarity
class TfidfMatcher:
    def __init__(self, names_norm: List[str]):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.X = self.vectorizer.fit_transform(names_norm)

    def score(self, query_norm: str) -> np.ndarray:
        q = self.vectorizer.transform([query_norm])
        sims = linear_kernel(q, self.X).ravel()
        return sims

# char TF-IDF (3-5 gram) for long strings and typos
class CharTfidfMatcher:
    def __init__(self, names_norm: List[str]):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1)
        self.X = self.vectorizer.fit_transform(names_norm)

    def score(self, query_norm: str) -> np.ndarray:
        q = self.vectorizer.transform([query_norm])
        sims = linear_kernel(q, self.X).ravel()
        return sims

