#!/usr/bin/env python3
"""Fine-tune DistilBERT Cross-Encoder on ESCI search relevance dataset."""
import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import load_split_data
from src.metrics.ranking_metrics import evaluate_ranking_dataframe, evaluate_classification
from src.models.cross_encoder import (
    MODEL_BACKBONE,
    LABEL_TO_IDX,
    CrossEncoderRelevanceModel,
    RelevancePredictor,
    get_tokenizer_and_model
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class PairDataset(Dataset):
    def __init__(self, queries, products, labels):
        self.queries = queries
        self.products = products
        self.labels = labels
        
    def __len__(self):
        return len(self.queries)
        
    def __getitem__(self, idx):
        return {
            "query": self.queries[idx],
            "product": self.products[idx],
            "label": self.labels[idx]
        }


def collate_fn(batch, tokenizer, max_length=48):
    queries = [item["query"] for item in batch]
    products = [item["product"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    
    encoded = tokenizer(
        queries,
        products,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": labels
    }


def train_cross_encoder(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_per_class: int = 500,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cpu"
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    logger.info("Preparing balanced stratified sample for efficient CPU transfer learning...")
    # Stratified balance across all 4 ESCI classes
    dfs = []
    for lbl in ["E", "S", "C", "I"]:
        sub = train_df[train_df["esci_label"] == lbl]
        dfs.append(sub.sample(n=min(sample_per_class, len(sub)), random_state=seed))
        
    balanced_train = pd.concat(dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info(f"Balanced training set: {len(balanced_train)} pairs (500 E, 500 S, 500 C, 500 I).")
    
    logger.info("Initializing DistilBERT tokenizer and backbone...")
    tokenizer, _ = get_tokenizer_and_model(MODEL_BACKBONE)
    model = CrossEncoderRelevanceModel(backbone=MODEL_BACKBONE, num_classes=4, freeze_encoder=True).to(device)
    
    def prep_inputs(df):
        q = df["query"].fillna("").astype(str).tolist()
        t = df["product_title"].fillna("").astype(str).tolist()
        b = df["product_brand"].fillna("").astype(str).tolist()
        prods = [f"{title} [SEP] brand: {brand}" if brand else title for title, brand in zip(t, b)]
        lbls = [LABEL_TO_IDX[lbl] for lbl in df["esci_label"]]
        return q, prods, lbls
        
    train_q, train_p, train_l = prep_inputs(balanced_train)
    train_dataset = PairDataset(train_q, train_p, train_l)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=48)
    )
    
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    logger.info(f"Training classifier head on CPU ({epochs} epochs, {len(train_loader)} batches/epoch)...")
    t0_train = time.time()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        logger.info(f"Epoch {epoch+1}/{epochs} completed | Avg Loss: {epoch_loss / len(train_loader):.4f}")
        
    train_duration = time.time() - t0_train
    logger.info(f"Training finished in {train_duration:.2f} seconds ({train_duration/60:.2f} mins).")
    
    predictor = RelevancePredictor(model, tokenizer, device=device)
    
    # Evaluate on held-out test split
    logger.info(f"Evaluating Cross-Encoder on held-out test split ({len(test_df)} pairs)...")
    test_eval = predictor.predict_dataframe(test_df, batch_size=64, max_length=48)
    
    ranking_res = evaluate_ranking_dataframe(test_eval, score_col="cross_encoder_score", k=10)
    cls_res = evaluate_classification(test_eval["esci_label"], test_eval["cross_encoder_pred_class"])
    
    logger.info(f"Cross-Encoder Results -> NDCG@10: {ranking_res['ndcg@10']:.4f}, MRR: {ranking_res['mrr']:.4f}")
    logger.info(f"Cross-Encoder Classification -> Accuracy: {cls_res['accuracy']:.4f}, Macro F1: {cls_res['macro_f1']:.4f}")
    
    # Latency benchmarking
    logger.info("Measuring inference latency (batch 1 and batch 32)...")
    single_q = [test_df.iloc[0]["query"]]
    single_p = [test_df.iloc[0]["product_title"]]
    # Warmup
    _ = predictor.predict_batch(single_q, single_p)
    
    n_lat_runs = 50
    t0 = time.perf_counter()
    for _ in range(n_lat_runs):
        _ = predictor.predict_batch(single_q, single_p)
    lat_b1_ms = ((time.perf_counter() - t0) / n_lat_runs) * 1000.0
    
    b32_q = test_df.iloc[:32]["query"].tolist()
    b32_p = test_df.iloc[:32]["product_title"].tolist()
    _ = predictor.predict_batch(b32_q, b32_p)
    
    t0 = time.perf_counter()
    for _ in range(n_lat_runs):
        _ = predictor.predict_batch(b32_q, b32_p)
    lat_b32_ms = (((time.perf_counter() - t0) / n_lat_runs) / 32.0) * 1000.0
    
    logger.info(f"Latency -> Batch 1: {lat_b1_ms:.2f} ms/pair | Batch 32: {lat_b32_ms:.2f} ms/pair")
    
    # Save artifacts
    model_dir = Path("models/cross_encoder")
    predictor.save(str(model_dir))
    
    results = {
        "model_name": "DistilBERT Cross-Encoder",
        "backbone": MODEL_BACKBONE,
        "type": "transformer_cross_encoder",
        "train_time_seconds": round(train_duration, 2),
        "ranking_metrics": ranking_res,
        "classification_metrics": cls_res,
        "latency_ms": {
            "batch_1_per_pair": round(lat_b1_ms, 3),
            "batch_32_per_pair": round(lat_b32_ms, 3)
        }
    }
    
    res_path = Path("results/cross_encoder_metrics.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        
    logger.info(f"Saved cross-encoder metrics to {res_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-per-class", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    train_df, val_df, test_df, _ = load_split_data("data")
    train_cross_encoder(
        train_df,
        val_df,
        test_df,
        sample_per_class=args.sample_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed
    )
