# E-Commerce Search Query Understanding & Product Relevance

[![CI](https://github.com/sunbreather99/ecommerce-search-relevance/actions/workflows/ci.yml/badge.svg)](https://github.com/sunbreather99/ecommerce-search-relevance/actions/workflows/ci.yml)

An end-to-end NLP and search ranking system for e-commerce product relevance (**E**xact, **S**ubstitute, **C**omplement, **I**rrelevant), query intent classification, and query rewriting, served via FastAPI and Docker.

---

## 1. Problem Statement

Given a shopper's search query and a candidate product (title, brand, description), the system must:
1. **Predict graded relevance** across the 4 ESCI classes (`E=3`, `S=2`, `C=1`, `I=0`) and rank candidates for the query.
2. **Classify query intent** (`exact_spec_or_model`, `attribute_constrained`, `broad_category`, `multi_term_descriptive`).
3. **Optionally rewrite queries** via lightweight spell-correction and synonym expansion.

---

## 2. Dataset & Zero-Leakage Split

- **Dataset:** [Amazon Shopping Queries Dataset (ESCI Task 1)](https://github.com/amazon-science/esci-data) (US English locale, streamed from HuggingFace mirror `spacemanidol/ESCI-product-dataset`).
- **License:** Apache 2.0
- **Download Script:** `python scripts/download_data.py --sample-size 60000 --seed 42`
- **Sampled Subset (seed `42`):**
  - **Total Pairs:** `60,095` across `347` complete queries (all candidate products per query preserved for valid ranking evaluation).
  - **Query-Grouped Split (Zero Query Leakage):**
    - **Train:** `241` queries (`41,563` pairs) — `I: 45.69%`, `C: 45.61%`, `S: 4.35%`, `E: 4.35%`
    - **Validation:** `52` queries (`9,190` pairs)
    - **Test:** `53` queries (`9,342` pairs)
  - Verified by `verify_query_split_integrity()` in `src/data/dataset.py`.

---

## 3. Approach

1. **Baseline 1 — TF-IDF Cosine Similarity:** Unsupervised lexical baseline using TF-IDF (1–2 n-grams) cosine similarity between query and product title.
2. **Baseline 2 — Hand-crafted Features + GBDT:** `HistGradientBoostingClassifier` (`class_weight="balanced"`) trained on 11 domain features: `tfidf_cos_title`, `tfidf_cos_desc`, `bm25_title`, `token_overlap_ratio`, `token_coverage_ratio`, `char_jaccard_3gram`, `length_ratio`, `query_len`, `title_len`, `brand_match`, `exact_match_flag`.
3. **Improved Model — DistilBERT Cross-Encoder:** PyTorch cross-encoder (`distilbert/distilbert-base-uncased-finetuned-sst-2-english` backbone with frozen encoder + 2-layer MLP head) trained for 3 epochs on a class-balanced stratified sample (`2,000` pairs: 500 per class) for CPU budget compliance (`10.75 min` training).
4. **Query Rewriting Extension:** `QueryRewriter` combining catalog-vocabulary spell correction (`difflib`, cutoff `0.86`) and e-commerce synonym expansion (`sneakers -> shoes`, `wireless -> bluetooth`, etc.).

---

## 4. Results (`results/metrics.json`)

Reproduced via:
- `python scripts/train_baseline.py`
- `python scripts/train_cross_encoder.py --sample-per-class 500 --epochs 3 --batch-size 32`
- `python scripts/evaluate.py`

| Model | NDCG@10 | MRR | Accuracy | Macro F1 | Latency (Batch 1) | Latency (Batch 32) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF Cosine Similarity** | **0.4032** | **0.3544** | — | — | **4.25 ms/pair** | **0.25 ms/pair** |
| **Hand-crafted Features + GBDT** | 0.3907 | 0.3511 | **0.3568** | **0.2673** | 52.03 ms/pair | 3.06 ms/pair |
| **DistilBERT Cross-Encoder (Frozen Backbone)** | 0.2466 | 0.1431 | 0.2547 | 0.1759 | 112.50 ms/pair | 81.45 ms/pair |

### Query Rewriting Ablation (12 of 53 test queries modified)
| Model | Original NDCG@10 | Rewritten NDCG@10 | Delta |
| :--- | :---: | :---: | :---: |
| **Hand-crafted Features + GBDT** | 0.3907 | **0.3984** | **+0.0077 (+1.96%)** |
| **DistilBERT Cross-Encoder** | 0.2466 | 0.2431 | -0.0035 (-1.40%) |

**Key Insight:** On a strict laptop CPU budget, freezing an SST-2 sentiment-pretrained DistilBERT backbone prevents attention heads from learning lexical matching and product-attribute alignment—resulting in lower NDCG@10 (`0.2466`) and 26x higher batch-32 latency (`81.45 ms` vs `3.06 ms`) than the domain-engineered GBDT. Meanwhile, query rewriting directly boosted the GBDT ranker (`0.3907 -> 0.3984`) by recovering lexical overlap on typos/synonyms.

---

## 5. Error Analysis (5 Concrete Examples from `results/metrics.json`)

1. **Query:** `"byrokko shine brown tanning cream"` | **Product:** `"L'Oréal Paris Sublime Bronze Luminous Bronzer Self-Tanning Lotion, 6.7 oz."`
   - **True:** `E` (and `S` duplicate entry) | **Predicted:** `I` (`score: 1.0977`)
   - *Why it failed:* Brand mismatch (`byrokko` vs `L'Oréal`) and synonym gap (`tanning cream` vs `self-tanning lotion`).
2. **Query:** `"cable matters 1ftpower"` | **Product:** `"Cable Matters 3-Pack Slim Series Short USB C Cable with 3A Fast Charging in Black 1 Foot..."`
   - **True:** `E` | **Predicted:** `C` (`score: 1.4580`)
   - *Why it failed:* Concatenated typo `"1ftpower"` breaks subword alignment with `"1 Foot"` when the transformer encoder is frozen.
3. **Query:** `"lettering"` | **Product:** `"Skinny Letterboard Letters Set (Letters Only) Rae Dunn Inspired Font Letters..."`
   - **True:** `I` | **Predicted:** `E` (`score: 1.6638`)
   - *Why it failed:* Single-word ambiguous query (`broad_category` intent); high surface overlap with `"Letterboard Letters"` fooled the model into predicting Exact.
4. **Query:** `"lettering"` | **Product:** `"Skinny Letterboard Letters Set (Letters Only)..."` (second variant/pair)
   - **True:** `C` | **Predicted:** `E` (`score: 1.6638`)
   - *Why it failed:* Distinguishing `Complement` vs `Exact` for underspecified queries requires behavioral click/co-purchase context missing from text alone.
5. **Query:** `"byrokko shine brown tanning cream"` | **Product:** `"L'Oréal Paris Sublime Bronze..."` (Substitute pair)
   - **True:** `S` | **Predicted:** `I` (`score: 1.0977`)
   - *Why it failed:* Without domain-specific retrieval pretraining (e.g., MS-MARCO), frozen SST-2 representations cannot infer functional substitutability across competing brands.

---

## 6. Limitations & What I Would Do Next at Production Scale

- **Limitations:** Sampled 60k pairs (`347` queries) for CPU feasibility; frozen SST-2 backbone lacks retrieval pretraining; severe class imbalance (`E+S` = 8.7% vs `C+I` = 91.3%).
- **Production Next Steps:**
  1. **Two-Stage Retrieval + Reranking:** Use a bi-encoder (`all-MiniLM-L6-v2` + FAISS) for candidate generation, followed by a GPU-fine-tuned `ms-marco-MiniLM-L-6-v2` cross-encoder (all layers unfrozen, trained with ListNet/LambdaRank loss).
  2. **Query Understanding:** Train a dedicated NER/attribute tagger (brand, size, color, unit) to enforce hard/soft attribute constraints.
  3. **Model Distillation & ONNX/INT8:** Distill the cross-encoder into a fast student or quantize to INT8 ONNX to meet <15ms p99 latency.

---

## 7. Quickstart & Serving

```bash
make data            # Download & sample 60k ESCI pairs (seed=42)
make eda             # Generate EDA stats & plots
make train-baseline  # Train TF-IDF & GBDT baselines
make train-improved  # Train DistilBERT cross-encoder
make eval            # Run ablation, error analysis & save results/metrics.json
make test            # Run pytest unit tests
make serve           # Start FastAPI on port 8000
```

Endpoint: `POST /rank` (accepts `query`, `products`, `rewrite_query`).
