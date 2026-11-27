#!/usr/bin/env python3
"""Exploratory Data Analysis script for ESCI search relevance dataset."""
import json
import logging
from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "for", "with", "to", "of", "by", "from",
    "is", "it", "this", "that", "these", "those"
}


def run_eda(data_dir: str = "data", output_dir: str = "results"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    train_path = Path(data_dir) / "train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run download_data.py first.")
        
    df = pd.read_parquet(train_path)
    logger.info(f"Loaded {len(df)} train pairs across {df['query_id'].nunique()} unique queries.")
    
    # 1. Query length statistics (unique queries)
    unique_queries = df[["query_id", "query"]].drop_duplicates()
    unique_queries["char_length"] = unique_queries["query"].str.len()
    unique_queries["token_length"] = unique_queries["query"].apply(lambda q: len(q.split()))
    
    query_stats = {
        "num_unique_queries": int(len(unique_queries)),
        "token_length_mean": float(unique_queries["token_length"].mean()),
        "token_length_median": float(unique_queries["token_length"].median()),
        "token_length_p95": float(np.percentile(unique_queries["token_length"], 95)),
        "token_length_min": int(unique_queries["token_length"].min()),
        "token_length_max": int(unique_queries["token_length"].max()),
        "char_length_mean": float(unique_queries["char_length"].mean()),
        "char_length_median": float(unique_queries["char_length"].median()),
    }
    
    # 2. Label distribution
    label_counts = df["esci_label"].value_counts().to_dict()
    label_percentages = (df["esci_label"].value_counts(normalize=True) * 100).round(2).to_dict()
    
    # 3. Most common query terms
    all_tokens = []
    for q in unique_queries["query"]:
        words = re.findall(r"\b[a-zA-Z0-9]+\b", q.lower())
        all_tokens.extend([w for w in words if w not in STOPWORDS and len(w) > 1])
    top_terms = Counter(all_tokens).most_common(20)
    
    # 4. Product title & description lengths
    df["title_token_len"] = df["product_title"].fillna("").apply(lambda t: len(t.split()))
    product_stats = {
        "title_token_mean": float(df["title_token_len"].mean()),
        "title_token_median": float(df["title_token_len"].median()),
        "title_token_p95": float(np.percentile(df["title_token_len"], 95)),
    }
    
    # 5. Extract 5 hard examples
    # Example 1: Synonym/Colloquial mismatch
    # Example 2: Complement vs Exact (high token overlap but different product class)
    # Example 3: Substitute
    # Example 4: Lexical overlap without relevance (I with token overlap)
    # Example 5: Exact match with low lexical overlap
    
    def token_overlap(row):
        q_tokens = set(re.findall(r"\b\w+\b", str(row["query"]).lower()))
        t_tokens = set(re.findall(r"\b\w+\b", str(row["product_title"]).lower()))
        if not q_tokens:
            return 0.0
        return len(q_tokens.intersection(t_tokens)) / len(q_tokens)
        
    df["overlap"] = df.apply(token_overlap, axis=1)
    
    # Filter for concrete hard examples
    hard_c = df[(df["esci_label"] == "C") & (df["overlap"] >= 0.6)].head(2)
    hard_i = df[(df["esci_label"] == "I") & (df["overlap"] >= 0.5)].head(2)
    hard_s = df[(df["esci_label"] == "S")].head(2)
    hard_e_low = df[(df["esci_label"] == "E") & (df["overlap"] <= 0.3)].head(2)
    
    hard_candidates = pd.concat([hard_c, hard_i, hard_s, hard_e_low])
    
    hard_examples = []
    for idx, row in hard_candidates.head(5).iterrows():
        hard_examples.append({
            "query": row["query"],
            "product_title": row["product_title"][:100],
            "brand": row["product_brand"],
            "esci_label": row["esci_label"],
            "token_overlap": round(float(row["overlap"]), 3),
            "challenge": (
                "High lexical overlap with query but is a Complement accessory, not target item"
                if row["esci_label"] == "C" else
                "Shares query keywords but product category is Irrelevant"
                if row["esci_label"] == "I" else
                "Direct substitute from another brand requiring semantic equivalence"
                if row["esci_label"] == "S" else
                "Exact match using synonymous vocabulary with low surface lexical overlap"
            )
        })
        
    eda_summary = {
        "query_length_stats": query_stats,
        "label_counts": label_counts,
        "label_percentages": label_percentages,
        "top_query_terms": top_terms,
        "product_length_stats": product_stats,
        "hard_examples": hard_examples,
    }
    
    with open(out_path / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
        
    # Generate Plots
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(unique_queries["token_length"], bins=range(1, 15), color="#2b5c8f", edgecolor="black", align="left")
    plt.title("Query Token Length Distribution")
    plt.xlabel("Number of Tokens")
    plt.ylabel("Query Count")
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    bars = plt.bar(list(label_counts.keys()), list(label_counts.values()), color=["#e74c3c", "#f39c12", "#3498db", "#2ecc71"])
    plt.title("ESCI Label Distribution (Train)")
    plt.xlabel("ESCI Label")
    plt.ylabel("Number of Pairs")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 300, f"{yval:,}", ha="center", va="bottom", fontsize=9)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = out_path / "eda_summary_plots.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    
    logger.info(f"Saved EDA stats to {out_path / 'eda_stats.json'} and plots to {plot_path}")
    return eda_summary


if __name__ == "__main__":
    run_eda()
