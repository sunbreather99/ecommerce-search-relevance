#!/usr/bin/env python3
"""Download and sample Amazon ESCI dataset with query-grouped split."""
import argparse
import gzip
import json
import logging
import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_URL = "https://huggingface.co/datasets/spacemanidol/ESCI-product-dataset/resolve/main/train.jsonl.gz"
SOURCE_NAME = "Amazon Shopping Queries Dataset (ESCI Task 1 - Query-Product Ranking)"
LICENSE = "Apache 2.0"
SOURCE_URL = "https://github.com/amazon-science/esci-data"


def download_and_sample(
    sample_size: int = 60000,
    seed: int = 42,
    output_dir: str = "data",
    url: str = DATA_URL
) -> Dict[str, Any]:
    """Stream ESCI dataset, sample complete queries, and create train/val/test splits."""
    random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Connecting to dataset source: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    collected_queries: List[Dict[str, Any]] = []
    total_pairs_collected = 0
    
    logger.info("Streaming and parsing records...")
    with urllib.request.urlopen(req, timeout=60) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            for line in gz:
                try:
                    item = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                
                query_id = str(item.get("query_id", ""))
                query_text = item.get("query", "")
                query_synonym = item.get("query-synonym", "")
                query_stem = item.get("query-stem", "")
                
                query_pairs: List[Dict[str, Any]] = []
                
                label_mapping = [
                    ("positive_passages", "E", 3.0),
                    ("positive_passages_substitute", "S", 2.0),
                    ("negative_passages_complement", "C", 1.0),
                    ("negative_passages_true", "I", 0.0),
                ]
                
                for key, label, grade in label_mapping:
                    passages = item.get(key, [])
                    for p in passages:
                        if isinstance(p, str):
                            try:
                                p = json.loads(p)
                            except Exception:
                                continue
                        if not isinstance(p, dict):
                            continue
                            
                        # Filter for US locale
                        if p.get("locale", "us") != "us":
                            continue
                            
                        docid = p.get("docid", "")
                        title = p.get("title", "")
                        text = p.get("text", "")
                        brand = p.get("brand", "")
                        bullet = p.get("bullet_points", "")
                        
                        if not docid or not title:
                            continue
                            
                        query_pairs.append({
                            "query_id": query_id,
                            "query": query_text,
                            "product_id": docid,
                            "product_title": title,
                            "product_description": text,
                            "product_brand": brand,
                            "product_bullet_point": bullet,
                            "product_locale": "us",
                            "esci_label": label,
                            "relevance_grade": grade,
                            "query_synonym": query_synonym,
                            "query_stem": query_stem,
                        })
                
                if query_pairs:
                    collected_queries.append({
                        "query_id": query_id,
                        "pairs": query_pairs
                    })
                    total_pairs_collected += len(query_pairs)
                    
                if total_pairs_collected >= sample_size:
                    break
                    
    logger.info(f"Collected {len(collected_queries)} unique queries, {total_pairs_collected} pairs.")
    
    # Deterministic query-level shuffle
    rng = random.Random(seed)
    rng.shuffle(collected_queries)
    
    # 70% Train, 15% Val, 15% Test at query level
    n_queries = len(collected_queries)
    n_train = int(n_queries * 0.70)
    n_val = int(n_queries * 0.15)
    
    train_query_blocks = collected_queries[:n_train]
    val_query_blocks = collected_queries[n_train:n_train + n_val]
    test_query_blocks = collected_queries[n_train + n_val:]
    
    def flatten_blocks(blocks):
        flat = []
        for b in blocks:
            flat.extend(b["pairs"])
        return pd.DataFrame(flat)
        
    train_df = flatten_blocks(train_query_blocks)
    val_df = flatten_blocks(val_query_blocks)
    test_df = flatten_blocks(test_query_blocks)
    
    # Verify zero query leakage
    train_q = set(train_df["query_id"])
    val_q = set(val_df["query_id"])
    test_q = set(test_df["query_id"])
    assert len(train_q.intersection(val_q)) == 0, "Query leakage in train-val!"
    assert len(train_q.intersection(test_q)) == 0, "Query leakage in train-test!"
    assert len(val_q.intersection(test_q)) == 0, "Query leakage in val-test!"
    
    # Save datasets
    train_path = out_path / "train.parquet"
    val_path = out_path / "val.parquet"
    test_path = out_path / "test.parquet"
    
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    
    summary = {
        "dataset_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "sampling_strategy": "query_grouped_deterministic",
        "seed": seed,
        "target_sample_size": sample_size,
        "total_pairs": len(train_df) + len(val_df) + len(test_df),
        "total_queries": n_queries,
        "train": {
            "num_queries": len(train_q),
            "num_pairs": len(train_df),
            "label_distribution": dict(Counter(train_df["esci_label"])),
        },
        "val": {
            "num_queries": len(val_q),
            "num_pairs": len(val_df),
            "label_distribution": dict(Counter(val_df["esci_label"])),
        },
        "test": {
            "num_queries": len(test_q),
            "num_pairs": len(test_df),
            "label_distribution": dict(Counter(test_df["esci_label"])),
        },
    }
    
    summary_path = out_path / "sample_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    logger.info(f"Saved dataset summary to {summary_path}")
    logger.info(f"Train pairs: {len(train_df)} | Val pairs: {len(val_df)} | Test pairs: {len(test_df)}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and sample ESCI dataset")
    parser.add_argument("--sample-size", type=int, default=60000, help="Target sample size in query-product pairs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for parquets")
    args = parser.parse_args()
    
    download_and_sample(sample_size=args.sample_size, seed=args.seed, output_dir=args.output_dir)
