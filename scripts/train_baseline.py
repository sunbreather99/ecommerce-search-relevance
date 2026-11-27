#!/usr/bin/env python3
"""Train and evaluate baseline models on ESCI search relevance dataset."""
import json
import logging
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data.dataset import load_split_data
from src.metrics.ranking_metrics import evaluate_ranking_dataframe, evaluate_classification
from src.models.baseline import TfidfCosineBaseline, HandcraftedGBDTBaseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def benchmark_latency(model, sample_df: pd.DataFrame, num_runs: int = 100):
    """Measure latency in ms per pair for single item (batch 1) and batch 32."""
    # Batch 1 latency
    single_pair = sample_df.head(1).copy()
    # Warmup
    _ = model.predict_score(single_pair)
    
    t0 = time.perf_counter()
    for _ in range(num_runs):
        _ = model.predict_score(single_pair)
    t1 = time.perf_counter()
    lat_b1_ms = ((t1 - t0) / num_runs) * 1000.0
    
    # Batch 32 latency
    batch_32 = sample_df.head(32).copy()
    _ = model.predict_score(batch_32)
    
    t0 = time.perf_counter()
    for _ in range(num_runs):
        _ = model.predict_score(batch_32)
    t1 = time.perf_counter()
    lat_b32_ms = (((t1 - t0) / num_runs) / 32.0) * 1000.0
    
    return round(lat_b1_ms, 3), round(lat_b32_ms, 3)


def main():
    logger.info("Loading train, val, test datasets...")
    train_df, val_df, test_df, summary = load_split_data("data")
    logger.info(f"Loaded {len(train_df)} train, {len(val_df)} val, {len(test_df)} test pairs.")
    
    # 1. Train and Evaluate TF-IDF Cosine Baseline
    logger.info("Fitting TF-IDF Cosine Baseline...")
    tfidf_baseline = TfidfCosineBaseline().fit(train_df)
    
    test_eval_df = test_df.copy()
    test_eval_df["tfidf_score"] = tfidf_baseline.predict_score(test_eval_df)
    tfidf_ranking = evaluate_ranking_dataframe(test_eval_df, score_col="tfidf_score", k=10)
    lat_b1, lat_b32 = benchmark_latency(tfidf_baseline, test_df)
    
    logger.info(f"TF-IDF Cosine -> NDCG@10: {tfidf_ranking['ndcg@10']:.4f}, MRR: {tfidf_ranking['mrr']:.4f}")
    
    tfidf_results = {
        "model_name": "TF-IDF Cosine Similarity",
        "type": "unsupervised_lexical",
        "ranking_metrics": tfidf_ranking,
        "latency_ms": {
            "batch_1_per_pair": lat_b1,
            "batch_32_per_pair": lat_b32
        }
    }
    
    # 2. Train and Evaluate Hand-crafted Feature GBDT Baseline
    logger.info("Fitting Hand-crafted Feature GBDT Baseline...")
    t_start = time.time()
    gbdt_baseline = HandcraftedGBDTBaseline(random_state=42).fit(train_df)
    t_train = time.time() - t_start
    logger.info(f"GBDT trained in {t_train:.2f} seconds.")
    
    test_eval_df["gbdt_score"] = gbdt_baseline.predict_score(test_eval_df)
    test_eval_df["gbdt_pred_class"] = gbdt_baseline.predict_class(test_eval_df)
    
    gbdt_ranking = evaluate_ranking_dataframe(test_eval_df, score_col="gbdt_score", k=10)
    gbdt_cls = evaluate_classification(test_eval_df["esci_label"], test_eval_df["gbdt_pred_class"])
    lat_b1_gbdt, lat_b32_gbdt = benchmark_latency(gbdt_baseline, test_df)
    
    logger.info(f"GBDT Baseline -> NDCG@10: {gbdt_ranking['ndcg@10']:.4f}, MRR: {gbdt_ranking['mrr']:.4f}")
    logger.info(f"GBDT Baseline -> Accuracy: {gbdt_cls['accuracy']:.4f}, Macro F1: {gbdt_cls['macro_f1']:.4f}")
    
    gbdt_results = {
        "model_name": "Hand-crafted Features + GBDT",
        "type": "supervised_tabular_lexical",
        "train_time_seconds": round(t_train, 2),
        "ranking_metrics": gbdt_ranking,
        "classification_metrics": gbdt_cls,
        "feature_names": gbdt_baseline.feature_names,
        "latency_ms": {
            "batch_1_per_pair": lat_b1_gbdt,
            "batch_32_per_pair": lat_b32_gbdt
        }
    }
    
    # Save model checkpoint
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    gbdt_baseline.save(str(model_dir / "gbdt_baseline.joblib"))
    
    # Save baseline metrics
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "tfidf_cosine": tfidf_results,
            "handcrafted_gbdt": gbdt_results
        }, f, indent=2)
        
    logger.info("Saved baseline artifacts to models/ and results/baseline_metrics.json")


if __name__ == "__main__":
    main()
