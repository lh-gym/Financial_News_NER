# Resume-Ready Project Description

- Ingested up to `120K` finance-related news titles from `GDELT 2.0 Global Knowledge Graph (GKG; PAGE TITLE)` and produced char-offset entity spans plus daily per-ticker event features for alpha research.
- Trained token-level NER on `FiNER-ORD` (BIO tags) using sparse features + Logistic Regression with BIO-constrained Viterbi decoding; tracked span-level metrics on the held-out test split.
- Resolved mentions to public equities through `OpenFIGI` symbology mapping; added QA gates (schema/null/duplicates/BIO validity) with machine-readable reports + FP/FN exports, and built a lightweight ticker-entity relationship graph.

## Note

- Replace the metric value in resumes (e.g. span-F1 `93.4`) with the exact value from your latest `data/output/metrics.json`.
