#!/usr/bin/env python3
"""Unified evaluation, query-rewriting ablation, and error analysis script."""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data.dataset import load_split_data, verify_query_split_integrity
from src.metrics.ranking_metrics import evaluate_ranking_dataframe, evaluate_classification
from src.models.baseline import TfidfCosineBaseline, HandcraftedGBDTBaseline
from src.models.cross_encoder import RelevancePredictor
from src.models.intent import classify_query_intent
from src.rewriting.query_rewriter import QueryRewriter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    train_df, val_df, test_df, summary = load_split_data("data")
    verify_query_split_integrity(train_df, val_df, test_df)

    # Load existing baseline & cross-encoder metrics
    with open("results/baseline_metrics.json", "r", encoding="utf-8") as f:
        baseline_metrics = json.load(f)
    with open("results/cross_encoder_metrics.json", "r", encoding="utf-8") as f:
        ce_metrics = json.load(f)

    # Load trained models
    gbdt_model = HandcraftedGBDTBaseline.load("models/gbdt_baseline.joblib")
    ce_predictor = RelevancePredictor.load("models/cross_encoder", device="cpu")

    # Fit QueryRewriter on training catalog titles
    rewriter = QueryRewriter().fit_vocabulary(
        train_df["product_title"].fillna("").tolist() + train_df["query"].fillna("").tolist(),
        min_freq=5,
    )

    # Query rewriting ablation on test_df
    logger.info("Running query rewriting ablation (spell-correction + synonym expansion)...")
    test_rewritten_df = test_df.copy()
    test_rewritten_df["original_query"] = test_rewritten_df["query"]
    test_rewritten_df["query"] = test_rewritten_df["query"].apply(
        lambda q: rewriter.rewrite(q, enable_spellcheck=True, enable_synonyms=True)
    )
    num_modified_queries = int(
        (test_rewritten_df[["query_id", "query", "original_query"]].drop_duplicates()["query"]
         != test_rewritten_df[["query_id", "query", "original_query"]].drop_duplicates()["original_query"]).sum()
    )

    # Evaluate Cross-Encoder on original test_df once
    logger.info("Evaluating Cross-Encoder on original test split...")
    ce_orig_eval = ce_predictor.predict_dataframe(test_df, batch_size=128, max_length=48)

    # Ablation on GBDT (fast) and Cross-Encoder (only re-score modified queries)
    test_rewritten_df["gbdt_rewritten_score"] = gbdt_model.predict_score(test_rewritten_df)
    gbdt_rewritten_rank = evaluate_ranking_dataframe(test_rewritten_df, score_col="gbdt_rewritten_score", k=10)

    modified_mask = test_rewritten_df["query"] != test_rewritten_df["original_query"]
    ce_rewritten_eval = ce_orig_eval.copy()
    if modified_mask.any():
        logger.info(f"Re-scoring {int(modified_mask.sum())} modified pairs with Cross-Encoder...")
        mod_scored = ce_predictor.predict_dataframe(test_rewritten_df[modified_mask], batch_size=128, max_length=48)
        ce_rewritten_eval.loc[modified_mask, "cross_encoder_score"] = mod_scored["cross_encoder_score"].values
    ce_rewritten_rank = evaluate_ranking_dataframe(ce_rewritten_eval, score_col="cross_encoder_score", k=10)

    # Query Intent distribution on test queries
    unique_test_q = test_df[["query_id", "query"]].drop_duplicates()
    intents = unique_test_q["query"].apply(lambda q: classify_query_intent(q)["intent"])
    intent_dist = intents.value_counts().to_dict()

    # Error analysis: collect 5 concrete errors from Cross-Encoder on original test_df
    logger.info("Extracting 5 concrete error analysis examples...")
    errors_df = ce_orig_eval[ce_orig_eval["esci_label"] != ce_orig_eval["cross_encoder_pred_class"]].copy()

    # Pick diverse failure modes: E predicted as I/C, I predicted as E/S, C predicted as E, S predicted as I
    selected_errors = []
    patterns = [("E", "I"), ("E", "C"), ("I", "E"), ("C", "E"), ("S", "I")]
    for true_lbl, pred_lbl in patterns:
        sub = errors_df[(errors_df["esci_label"] == true_lbl) & (errors_df["cross_encoder_pred_class"] == pred_lbl)]
        if len(sub) > 0:
            row = sub.iloc[0]
            selected_errors.append({
                "query": str(row["query"]),
                "product_title": str(row["product_title"])[:110],
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "predicted_score": round(float(row["cross_encoder_score"]), 4),
            })

    # Fallback if any pattern missing
    if len(selected_errors) < 5:
        for _, row in errors_df.head(10).iterrows():
            if len(selected_errors) >= 5:
                break
            entry = {
                "query": str(row["query"]),
                "product_title": str(row["product_title"])[:110],
                "true_label": str(row["esci_label"]),
                "predicted_label": str(row["cross_encoder_pred_class"]),
                "predicted_score": round(float(row["cross_encoder_score"]), 4),
            }
            if entry not in selected_errors:
                selected_errors.append(entry)

    # Consolidate unified results/metrics.json
    unified_metrics = {
        "dataset": {
            "name": summary.get("dataset_name"),
            "seed": summary.get("seed"),
            "total_pairs": summary.get("total_pairs"),
            "total_queries": summary.get("total_queries"),
            "test_queries": summary["test"]["num_queries"],
            "test_pairs": summary["test"]["num_pairs"],
        },
        "models": {
            "tfidf_cosine": baseline_metrics["tfidf_cosine"],
            "handcrafted_gbdt": baseline_metrics["handcrafted_gbdt"],
            "distilbert_cross_encoder": ce_metrics,
        },
        "query_rewriting_ablation": {
            "num_test_queries_modified": num_modified_queries,
            "total_test_queries": int(len(unique_test_q)),
            "gbdt_original_ndcg@10": baseline_metrics["handcrafted_gbdt"]["ranking_metrics"]["ndcg@10"],
            "gbdt_rewritten_ndcg@10": gbdt_rewritten_rank["ndcg@10"],
            "cross_encoder_original_ndcg@10": ce_metrics["ranking_metrics"]["ndcg@10"],
            "cross_encoder_rewritten_ndcg@10": ce_rewritten_rank["ndcg@10"],
        },
        "query_intent_distribution_test": intent_dist,
        "error_analysis_examples": selected_errors[:5],
    }

    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(unified_metrics, f, indent=2)

    logger.info("Saved consolidated evaluation metrics to results/metrics.json")


if __name__ == "__main__":
    main()
