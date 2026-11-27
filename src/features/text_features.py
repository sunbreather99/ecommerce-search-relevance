"""Feature extraction for lexical and hand-crafted search relevance baselines."""
import math
import re
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import paired_cosine_distances


def get_tokens(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens."""
    if not text or not isinstance(text, str):
        return []
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def get_char_ngrams(text: str, n: int = 3) -> set:
    """Extract character n-grams."""
    if not text or not isinstance(text, str):
        return set()
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if len(cleaned) < n:
        return {cleaned}
    return {cleaned[i:i+n] for i in range(len(cleaned) - n + 1)}


class BM25Scorer:
    """In-memory BM25 index built over candidate documents for fast scoring."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: Dict[str, int] = Counter()
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0
        
    def fit(self, corpus: List[str]):
        """Fit BM25 statistics on document corpus."""
        self.n_docs = len(corpus)
        self.doc_len = []
        self.doc_freqs = Counter()
        
        for doc in corpus:
            tokens = get_tokens(doc)
            self.doc_len.append(len(tokens))
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] += 1
                
        self.avgdl = float(np.mean(self.doc_len)) if self.doc_len else 1.0
        
        # Precompute Robertson-Spärck Jones IDF
        for token, freq in self.doc_freqs.items():
            self.idf[token] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        return self
        
    def score_pair(self, query: str, document: str) -> float:
        """Compute BM25 score between a query and a document."""
        q_tokens = get_tokens(query)
        d_tokens = get_tokens(document)
        d_len = len(d_tokens)
        if d_len == 0 or not q_tokens:
            return 0.0
            
        d_counts = Counter(d_tokens)
        score = 0.0
        for token in q_tokens:
            if token in self.idf:
                tf = d_counts.get(token, 0)
                if tf > 0:
                    numerator = self.idf[token] * tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (1.0 - self.b + self.b * (d_len / self.avgdl))
                    score += numerator / denominator
        return float(score)


class FeaturePipeline:
    """Extracts hand-crafted ranking features and TF-IDF representations."""
    def __init__(self, max_tfidf_features: int = 25000):
        self.max_tfidf_features = max_tfidf_features
        self.tfidf_title = TfidfVectorizer(max_features=max_tfidf_features, stop_words="english", ngram_range=(1, 2))
        self.tfidf_desc = TfidfVectorizer(max_features=max_tfidf_features, stop_words="english", ngram_range=(1, 1))
        self.bm25_title = BM25Scorer()
        self.is_fitted = False
        
    def fit(self, df: pd.DataFrame):
        """Fit TF-IDF and BM25 statistics on training data."""
        titles = df["product_title"].fillna("").astype(str).tolist()
        descriptions = df["product_description"].fillna("").astype(str).tolist()
        
        self.tfidf_title.fit(titles + df["query"].fillna("").astype(str).tolist())
        self.tfidf_desc.fit(descriptions + df["query"].fillna("").astype(str).tolist())
        self.bm25_title.fit(titles)
        self.is_fitted = True
        return self
        
    def compute_tfidf_similarity(self, queries: List[str], titles: List[str]) -> np.ndarray:
        """Direct vector similarity computation without full tabular feature extraction."""
        q_vec = self.tfidf_title.transform(queries)
        t_vec = self.tfidf_title.transform(titles)
        dist = paired_cosine_distances(q_vec, t_vec)
        return np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)

    def extract_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Extract dense feature matrix from dataframe."""
        if not self.is_fitted:
            raise ValueError("FeaturePipeline must be fitted before extracting features.")
            
        queries = df["query"].fillna("").astype(str).tolist()
        titles = df["product_title"].fillna("").astype(str).tolist()
        descs = df["product_description"].fillna("").astype(str).tolist()
        brands = df["product_brand"].fillna("").astype(str).tolist()
        
        # 1. TF-IDF Cosine Similarities
        q_vec_title = self.tfidf_title.transform(queries)
        t_vec_title = self.tfidf_title.transform(titles)
        
        # paired cosine distance = 1 - cosine_similarity -> similarity = 1 - distance
        dist_title = paired_cosine_distances(q_vec_title, t_vec_title)
        tfidf_cos_title = np.clip(1.0 - dist_title, 0.0, 1.0)
        
        q_vec_desc = self.tfidf_desc.transform(queries)
        d_vec_desc = self.tfidf_desc.transform(descs)
        dist_desc = paired_cosine_distances(q_vec_desc, d_vec_desc)
        tfidf_cos_desc = np.clip(1.0 - dist_desc, 0.0, 1.0)
        
        feature_names = [
            "tfidf_cos_title",
            "tfidf_cos_desc",
            "bm25_title",
            "token_overlap_ratio",
            "token_coverage_ratio",
            "char_jaccard_3gram",
            "length_ratio",
            "query_len",
            "title_len",
            "brand_match",
            "exact_match_flag"
        ]
        
        rows = []
        for i in range(len(df)):
            q = queries[i]
            t = titles[i]
            b = brands[i]
            
            q_tok = get_tokens(q)
            t_tok = get_tokens(t)
            q_set = set(q_tok)
            t_set = set(t_tok)
            
            # Token overlaps
            overlap = len(q_set.intersection(t_set))
            tok_overlap_ratio = overlap / len(q_set) if q_set else 0.0
            tok_coverage_ratio = overlap / len(t_set) if t_set else 0.0
            
            # Char n-gram Jaccard
            q_char = get_char_ngrams(q, 3)
            t_char = get_char_ngrams(t, 3)
            union_char = q_char.union(t_char)
            char_jaccard = len(q_char.intersection(t_char)) / len(union_char) if union_char else 0.0
            
            # Length ratio
            len_ratio = len(q_tok) / max(1, len(t_tok))
            
            # Brand match
            brand_tok = set(get_tokens(b))
            brand_match = 1.0 if brand_tok and brand_tok.issubset(q_set) else 0.0
            
            # Exact match flag
            exact_flag = 1.0 if q.strip().lower() == t.strip().lower() else 0.0
            
            # BM25 title score
            bm25_score = self.bm25_title.score_pair(q, t)
            
            rows.append([
                float(tfidf_cos_title[i]),
                float(tfidf_cos_desc[i]),
                float(bm25_score),
                float(tok_overlap_ratio),
                float(tok_coverage_ratio),
                float(char_jaccard),
                float(len_ratio),
                float(len(q_tok)),
                float(len(t_tok)),
                float(brand_match),
                float(exact_flag)
            ])
            
        return np.array(rows, dtype=np.float32), feature_names
