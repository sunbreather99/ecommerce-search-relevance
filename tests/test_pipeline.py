"""Unit tests for data processing, ranking metrics, query rewriting, and FastAPI endpoint."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.dataset import verify_query_split_integrity
from src.data.preprocess import clean_text, build_pair_text
from src.metrics.ranking_metrics import dcg_at_k, ndcg_at_k, reciprocal_rank, evaluate_ranking_dataframe
from src.models.intent import classify_query_intent
from src.rewriting.query_rewriter import QueryRewriter
from src.api.app import app


def test_clean_text():
    raw = "  Nike &amp; Adidas <b>Running</b> Shoes\n\t  "
    assert clean_text(raw) == "nike & adidas running shoes"
    assert clean_text(None) == ""


def test_build_pair_text():
    q, p = build_pair_text("Running Shoes!", "Air Zoom", "Great shoe", "Nike")
    assert q == "running shoes!"
    assert "brand: nike" in p
    assert "title: air zoom" in p


def test_verify_query_split_integrity():
    df1 = pd.DataFrame({"query_id": ["q1", "q2"]})
    df2 = pd.DataFrame({"query_id": ["q3"]})
    df3 = pd.DataFrame({"query_id": ["q4"]})
    assert verify_query_split_integrity(df1, df2, df3) is True

    df_leak = pd.DataFrame({"query_id": ["q1", "q5"]})
    with pytest.raises(AssertionError):
        verify_query_split_integrity(df1, df_leak, df3)


def test_ranking_metrics():
    # Perfect ordering: 3, 2, 1, 0 -> NDCG@10 = 1.0, MRR = 1.0
    assert np.isclose(ndcg_at_k([3.0, 2.0, 1.0, 0.0], k=10), 1.0)
    assert np.isclose(reciprocal_rank([3.0, 0.0, 0.0], threshold=2.0), 1.0)
    assert np.isclose(reciprocal_rank([0.0, 1.0, 2.0], threshold=2.0), 1.0 / 3.0)
    assert ndcg_at_k([0.0, 0.0], k=10) == 0.0


def test_evaluate_ranking_dataframe():
    df = pd.DataFrame({
        "query_id": ["q1", "q1", "q2", "q2"],
        "score": [0.9, 0.1, 0.2, 0.8],
        "relevance_grade": [3.0, 0.0, 0.0, 3.0],
    })
    res = evaluate_ranking_dataframe(df, score_col="score", k=10)
    assert np.isclose(res["ndcg@10"], 1.0)
    assert np.isclose(res["mrr"], 1.0)
    assert res["num_evaluated_queries"] == 2


def test_query_intent_and_rewriter():
    assert classify_query_intent("iphone 13 case")["intent"] == "exact_spec_or_model"
    assert classify_query_intent("black leather jacket")["intent"] == "attribute_constrained"
    assert classify_query_intent("headphones")["intent"] == "broad_category"

    rewriter = QueryRewriter(vocabulary={"running", "shoes", "nike"})
    assert rewriter.correct_token("runing") == "running"
    rewritten = rewriter.rewrite("runing sneakers", enable_spellcheck=True, enable_synonyms=True)
    assert "running" in rewritten
    assert "shoes" in rewritten


def test_api_health():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
