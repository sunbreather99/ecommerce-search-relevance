"""Evaluation metrics for e-commerce search relevance and ranking."""
from typing import Dict, List, Sequence, Union
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def dcg_at_k(r: Sequence[float], k: int = 10, method: str = "exp") -> float:
    """Compute Discounted Cumulative Gain at rank K.
    
    Args:
        r: Relevance scores in rank order.
        k: Rank cutoff.
        method: "exp" uses (2^rel - 1) / log2(i+1); "linear" uses rel / log2(i+1).
    """
    r = np.asarray(r, dtype=np.float64)[:k]
    if r.size == 0:
        return 0.0
    if method == "exp":
        gains = (2.0 ** r) - 1.0
    else:
        gains = r
    discounts = np.log2(np.arange(2, r.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(r: Sequence[float], k: int = 10, method: str = "exp") -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    dcg_val = dcg_at_k(r, k, method)
    # Ideal DCG: sorted descending
    ideal_r = sorted(r, reverse=True)
    idcg_val = dcg_at_k(ideal_r, k, method)
    if idcg_val <= 0.0:
        return 0.0
    return float(dcg_val / idcg_val)


def reciprocal_rank(r: Sequence[float], threshold: float = 2.0) -> float:
    """Compute Reciprocal Rank for first item with relevance >= threshold (e.g. Exact or Substitute)."""
    for idx, val in enumerate(r):
        if val >= threshold:
            return 1.0 / (idx + 1)
    return 0.0


def evaluate_ranking_dataframe(
    df: pd.DataFrame,
    score_col: str,
    query_id_col: str = "query_id",
    grade_col: str = "relevance_grade",
    k: int = 10
) -> Dict[str, float]:
    """Compute mean NDCG@K and MRR across queries on a ranked DataFrame."""
    ndcg_list: List[float] = []
    mrr_list: List[float] = []
    
    grouped = df.groupby(query_id_col)
    for qid, group in grouped:
        # Sort group by model score descending
        sorted_group = group.sort_values(by=score_col, ascending=False)
        grades = sorted_group[grade_col].tolist()
        
        ndcg_list.append(ndcg_at_k(grades, k=k, method="exp"))
        mrr_list.append(reciprocal_rank(grades, threshold=2.0))
        
    return {
        f"ndcg@{k}": float(np.mean(ndcg_list)) if ndcg_list else 0.0,
        "mrr": float(np.mean(mrr_list)) if mrr_list else 0.0,
        "num_evaluated_queries": len(ndcg_list),
    }


def evaluate_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = ("E", "S", "C", "I")
) -> Dict[str, float]:
    """Compute Accuracy, Macro F1, and per-class F1."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    
    per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_f1 = {f"f1_{label}": float(score) for label, score in zip(labels, per_class)}
    
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        **per_class_f1
    }
