"""Transformer Cross-Encoder for search query understanding and relevance ranking."""
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_BACKBONE = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
LABEL_TO_IDX = {"E": 0, "S": 1, "C": 2, "I": 3}
IDX_TO_LABEL = {0: "E", 1: "S", 2: "C", 3: "I"}
GRADE_WEIGHTS = torch.tensor([3.0, 2.0, 1.0, 0.0], dtype=torch.float32)


def get_tokenizer_and_model(backbone: str = MODEL_BACKBONE):
    """Load tokenizer and model with local cache fallback."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
        encoder = AutoModel.from_pretrained(backbone, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(backbone)
        encoder = AutoModel.from_pretrained(backbone)
    return tokenizer, encoder


class CrossEncoderRelevanceModel(nn.Module):
    """DistilBERT-based cross-encoder for joint query-product relevance classification and scoring."""
    def __init__(self, backbone: str = MODEL_BACKBONE, num_classes: int = 4, freeze_encoder: bool = True):
        super().__init__()
        self.backbone_name = backbone
        _, self.encoder = get_tokenizer_and_model(backbone)
        
        # Freeze backbone encoder weights for fast and stable CPU training
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
                
        hidden_size = self.encoder.config.dim
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls_rep = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_rep)
        return logits


class RelevancePredictor:
    """High-level wrapper for tokenization, inference, and ranking scores."""
    def __init__(self, model: CrossEncoderRelevanceModel, tokenizer: AutoTokenizer, device: str = "cpu"):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.grade_weights = GRADE_WEIGHTS.to(device)
        self.model.eval()
        
    def predict_batch(self, queries: List[str], products: List[str], max_length: int = 48) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict class probabilities, predicted class labels, and expected relevance grades."""
        encoded = self.tokenizer(
            queries,
            products,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probas = torch.softmax(logits, dim=-1)
            pred_classes = torch.argmax(probas, dim=-1)
            scores = torch.sum(probas * self.grade_weights, dim=-1)
            
        probas_np = probas.cpu().numpy()
        pred_labels = [IDX_TO_LABEL[int(idx)] for idx in pred_classes.cpu().numpy()]
        scores_np = scores.cpu().numpy()
        
        return probas_np, pred_labels, scores_np
        
    def predict_dataframe(self, df: pd.DataFrame, batch_size: int = 64, max_length: int = 48) -> pd.DataFrame:
        """Add predicted scores and classes to an evaluation dataframe."""
        queries = df["query"].fillna("").astype(str).tolist()
        titles = df["product_title"].fillna("").astype(str).tolist()
        brands = df["product_brand"].fillna("").astype(str).tolist()
        
        products = [
            f"{t} [SEP] brand: {b}" if b else t
            for t, b in zip(titles, brands)
        ]
        
        all_scores = []
        all_preds = []
        
        for i in range(0, len(queries), batch_size):
            b_q = queries[i:i + batch_size]
            b_p = products[i:i + batch_size]
            _, pred_labels, scores_np = self.predict_batch(b_q, b_p, max_length=max_length)
            all_scores.extend(scores_np)
            all_preds.extend(pred_labels)
            
        res_df = df.copy()
        res_df["cross_encoder_score"] = all_scores
        res_df["cross_encoder_pred_class"] = all_preds
        return res_df
        
    def save(self, output_dir: str):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "cross_encoder.pt")
        self.tokenizer.save_pretrained(str(path / "tokenizer"))
        
    @classmethod
    def load(cls, output_dir: str, device: str = "cpu") -> "RelevancePredictor":
        path = Path(output_dir)
        tokenizer = AutoTokenizer.from_pretrained(str(path / "tokenizer"))
        model = CrossEncoderRelevanceModel()
        model.load_state_dict(torch.load(path / "cross_encoder.pt", map_location=device, weights_only=True))
        return cls(model, tokenizer, device=device)
