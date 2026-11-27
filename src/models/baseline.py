"""Baseline models for search relevance: TF-IDF Cosine & Handcrafted Feature GBDT."""
import joblib
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.features.text_features import FeaturePipeline


class TfidfCosineBaseline:
    """Unsupervised lexical baseline ranking candidates by TF-IDF cosine similarity."""
    def __init__(self):
        self.pipeline = FeaturePipeline()
        
    def fit(self, df: pd.DataFrame):
        self.pipeline.fit(df)
        return self
        
    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        queries = df["query"].fillna("").astype(str).tolist()
        titles = df["product_title"].fillna("").astype(str).tolist()
        return self.pipeline.compute_tfidf_similarity(queries, titles)


class HandcraftedGBDTBaseline:
    """Supervised ranking baseline using hand-crafted features + GBDT classifier."""
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.pipeline = FeaturePipeline()
        self.clf = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.08,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=10
        )
        self.classes_ = ["E", "S", "C", "I"]
        self.label_weights = np.array([3.0, 2.0, 1.0, 0.0], dtype=np.float32)
        
    def fit(self, df: pd.DataFrame):
        self.pipeline.fit(df)
        X, self.feature_names = self.pipeline.extract_features(df)
        y = df["esci_label"].values
        self.clf.fit(X, y)
        self.classes_ = list(self.clf.classes_)
        # Align grade weights with class order
        grade_map = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}
        self.label_weights = np.array([grade_map[c] for c in self.classes_], dtype=np.float32)
        return self
        
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self.pipeline.extract_features(df)
        return self.clf.predict_proba(X)
        
    def predict_class(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self.pipeline.extract_features(df)
        return self.clf.predict(X)
        
    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Expected relevance score: sum_c grade(c) * P(class = c)."""
        probas = self.predict_proba(df)
        return np.dot(probas, self.label_weights)
        
    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        
    @classmethod
    def load(cls, filepath: str) -> "HandcraftedGBDTBaseline":
        return joblib.load(filepath)
