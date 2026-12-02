"""FastAPI serving application for e-commerce search product ranking and query intent."""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.baseline import HandcraftedGBDTBaseline
from src.models.cross_encoder import RelevancePredictor
from src.models.intent import classify_query_intent
from src.rewriting.query_rewriter import QueryRewriter

app = FastAPI(
    title="E-Commerce Search Relevance API",
    description="Predicts query intent and ranks candidate products using a fine-tuned DistilBERT Cross-Encoder (with GBDT fallback).",
    version="1.0.0",
)


class CandidateProduct(BaseModel):
    product_id: str
    title: str
    description: Optional[str] = ""
    brand: Optional[str] = ""


class RankRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Shopper search query")
    products: List[CandidateProduct] = Field(..., min_length=1, description="Candidate products to rank")
    rewrite_query: bool = Field(False, description="Apply lightweight spell-check and synonym expansion")


class RankedProduct(BaseModel):
    product_id: str
    title: str
    score: float
    predicted_label: str
    rank: int


class RankResponse(BaseModel):
    query: str
    rewritten_query: str
    query_intent: dict
    model_used: str
    results: List[RankedProduct]


@lru_cache(maxsize=1)
def load_ranker():
    """Load Cross-Encoder if available, else fall back to GBDT baseline."""
    ce_dir = Path("models/cross_encoder")
    if ce_dir.exists() and (ce_dir / "cross_encoder.pt").exists():
        return "distilbert_cross_encoder", RelevancePredictor.load(str(ce_dir), device="cpu")
    gbdt_path = Path("models/gbdt_baseline.joblib")
    if gbdt_path.exists():
        return "handcrafted_gbdt", HandcraftedGBDTBaseline.load(str(gbdt_path))
    return None, None


@app.get("/health")
def health():
    model_name, _ = load_ranker()
    return {"status": "ok", "model_loaded": model_name or "none"}


@app.post("/rank", response_model=RankResponse)
def rank_products(request: RankRequest):
    model_name, model = load_ranker()
    if model is None:
        raise HTTPException(status_code=503, detail="No trained model checkpoint found in models/.")

    rewriter = QueryRewriter()
    effective_query = rewriter.rewrite(request.query) if request.rewrite_query else request.query
    intent_info = classify_query_intent(request.query)

    if model_name == "distilbert_cross_encoder":
        queries = [effective_query] * len(request.products)
        prod_texts = [
            f"{p.title} [SEP] brand: {p.brand}" if p.brand else p.title
            for p in request.products
        ]
        _, pred_labels, scores = model.predict_batch(queries, prod_texts)
        scored = [
            {
                "product_id": p.product_id,
                "title": p.title,
                "score": round(float(s), 4),
                "predicted_label": lbl,
            }
            for p, s, lbl in zip(request.products, scores, pred_labels)
        ]
    else:
        import pandas as pd

        df = pd.DataFrame([
            {
                "query": effective_query,
                "product_title": p.title,
                "product_description": p.description or "",
                "product_brand": p.brand or "",
            }
            for p in request.products
        ])
        scores = model.predict_score(df)
        labels = model.predict_class(df)
        scored = [
            {
                "product_id": p.product_id,
                "title": p.title,
                "score": round(float(s), 4),
                "predicted_label": str(lbl),
            }
            for p, s, lbl in zip(request.products, scores, labels)
        ]

    scored.sort(key=lambda x: x["score"], reverse=True)
    ranked = [
        RankedProduct(rank=idx + 1, **item)
        for idx, item in enumerate(scored)
    ]

    return RankResponse(
        query=request.query,
        rewritten_query=effective_query,
        query_intent=intent_info,
        model_used=model_name,
        results=ranked,
    )
