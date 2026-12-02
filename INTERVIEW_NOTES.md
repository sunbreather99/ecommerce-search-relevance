# Interview Notes: E-Commerce Search Relevance

1. **Why did you split the ESCI dataset by `query_id` instead of a random row split?**
   A random row split puts different products for the same query into both train and test. The model memorizes query-specific priors (e.g., label distributions for `"iphone 13"`), leaking test information and making NDCG@10 invalid because candidate lists are fragmented. Grouping by `query_id` guarantees zero query overlap.

2. **Why did TF-IDF Cosine (`0.4032`) and GBDT (`0.3907`) outperform the frozen DistilBERT Cross-Encoder (`0.2466`)?**
   Under a strict laptop CPU budget, we froze the DistilBERT encoder (`distilbert-base-uncased-finetuned-sst-2-english`) and only trained the 2-layer MLP head on 2,000 pairs. Because SST-2 is pretrained for sentiment analysis—not semantic matching—its frozen `[CLS]` token does not encode lexical overlap or brand/attribute alignment, whereas BM25, TF-IDF, and char n-gram Jaccard capture them directly.

3. **How would you fix the Cross-Encoder if given a GPU?**
   Unfreeze all transformer layers, start from a retrieval-pretrained checkpoint like `cross-encoder/ms-marco-MiniLM-L-6-v2`, train on all 41k pairs with a pairwise/listwise ranking loss (e.g., MarginRankingLoss or LambdaLoss) instead of pure 4-class CrossEntropy, and use hard negatives (`C` and `I` with high token overlap).

4. **Why is Macro F1 (`0.2673` for GBDT) so much lower than Accuracy (`0.3568`)?**
   ESCI has heavy class imbalance: `I` (45.7%) and `C` (45.6%) dominate, while `E` and `S` are only 4.35% each. Macro F1 weights all 4 classes equally, so low F1 on minority classes (`E`: `0.112`, `S`: `0.138`) drags down the macro average.

5. **Why did you use exponential gain `(2^rel - 1)` in NDCG@10?**
   With `E=3, S=2, C=1, I=0`, exponential gain assigns `7` to Exact, `3` to Substitute, `1` to Complement, and `0` to Irrelevant—strongly prioritizing Exact matches at the top of the SERP over Complements.

6. **How did you convert 4-class probabilities into a single ranking score?**
   We compute the expected relevance grade: $\sum_{c \in \{E,S,C,I\}} \text{grade}(c) \cdot P(c \mid q, p)$. This preserves smooth ordering across ties compared to argmax class labels.

7. **Why did Query Rewriting help GBDT (`0.3907 -> 0.3984`) but slightly hurt the frozen Cross-Encoder (`0.2466 -> 0.2431`)?**
   Lexical features (TF-IDF, BM25, token overlap) miss exact matches when shoppers make typos (`1ftpower`) or use synonyms (`sneakers` vs `shoes`), so rewriting recovers recall. For the frozen Cross-Encoder, appending extra synonym tokens altered the sentence length and `[CLS]` distribution without the encoder being tuned to ignore noise.

8. **Explain the latency numbers you measured and how they impact production serving.**
   TF-IDF takes `4.25 ms` (batch 1) / `0.25 ms/pair` (batch 32); GBDT takes `52.03 ms` / `3.06 ms/pair`; DistilBERT takes `112.50 ms` / `81.45 ms/pair`. In production, a `81 ms/pair` cross-encoder cannot score 1,000 candidates in real time—you must use it only as a Stage-2/Stage-3 reranker on the top 20–50 items.

9. **What is the difference between `Complement (C)` and `Substitute (S)` in e-commerce search, and why is it hard?**
   A `Substitute` fulfills the same shopper intent (e.g., Adidas running shoes for `"nike running shoes"`), whereas a `Complement` is an accessory used *with* the item (e.g., shoe laces or insoles). Both share high keyword overlap with the query, which fools lexical models.

10. **What does your `POST /rank` FastAPI endpoint return?**
    It classifies query intent (`classify_query_intent`), optionally rewrites the query (`QueryRewriter`), scores all candidate products, and returns them sorted descending by expected relevance score with predicted ESCI class labels.
