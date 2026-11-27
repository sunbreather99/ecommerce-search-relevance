"""Dataset loader and split verification for ESCI relevance data."""
import json
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd


# Graded relevance mapping following the Amazon KDD Cup 2022 ESCI benchmark
LABEL_TO_GRADE = {
    "E": 3.0,  # Exact: Product matches all features of query
    "S": 2.0,  # Substitute: Product is a functional substitute
    "C": 1.0,  # Complement: Product can be used with target product
    "I": 0.0,  # Irrelevant: Product is completely irrelevant
}

# Probability / normalized relevance mapping
LABEL_TO_PROB = {
    "E": 1.0,
    "S": 0.1,
    "C": 0.01,
    "I": 0.0,
}

LABEL_NAMES = ["E", "S", "C", "I"]


def load_split_data(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Load train, val, test parquet files and summary metadata."""
    dir_path = Path(data_dir)
    train_path = dir_path / "train.parquet"
    val_path = dir_path / "val.parquet"
    test_path = dir_path / "test.parquet"
    summary_path = dir_path / "sample_summary.json"
    
    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError(
            f"Dataset files not found in {data_dir}. Run 'python scripts/download_data.py' first."
        )
        
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    
    summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
            
    return train_df, val_df, test_df, summary


def verify_query_split_integrity(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
    """Verify strictly zero query leakage across splits."""
    train_queries = set(train_df["query_id"].unique())
    val_queries = set(val_df["query_id"].unique())
    test_queries = set(test_df["query_id"].unique())
    
    train_val_overlap = train_queries.intersection(val_queries)
    train_test_overlap = train_queries.intersection(test_queries)
    val_test_overlap = val_queries.intersection(test_queries)
    
    assert len(train_val_overlap) == 0, f"Query leakage train-val: {len(train_val_overlap)} queries"
    assert len(train_test_overlap) == 0, f"Query leakage train-test: {len(train_test_overlap)} queries"
    assert len(val_test_overlap) == 0, f"Query leakage val-test: {len(val_test_overlap)} queries"
    
    return True
