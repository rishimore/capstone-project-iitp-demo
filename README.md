# Zomato Order Intelligence Platform (capstone)

Delivery-time, cancellation-risk and support-assistant system, built end to end in one repository.
The scenario is fictional. All data is synthetic and is produced by `data/generate_data.py` (seed 2026).
No real Zomato data, policy or system is involved.

| Part | What it builds | Status |
|---|---|---|
| A | Cleaned, audited, split, documented order data | done: `reports/partA_data_audit.md` |
| B | ETA regression, cancellation-risk classifier, neural challenger | done: `reports/partB_*.md`, `models/`, `experiments/experiment_log.csv` |
| C | Customer segments, anomaly detection, recommender | done: `reports/partC_customer_intelligence.md` |
| D | Support assistant (triage, RAG, guardrails, evaluation) | done: `reports/partD_support_assistant.md` |
| E | API, release gates, monitoring, drift, fairness, docs | to do |

## Environment

- Python **3.12.13**, CPU only, on Windows 11. The environment was created with `uv venv --python 3.12 .venv`.
- Library versions are pinned exactly in `requirements.txt`. Stack: NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1,
  imbalanced-learn 0.14.2, XGBoost 3.4.1, SHAP 0.54.1, and PyTorch 2.15.0 (CPU-only build, installed from PyTorch's CPU wheel index).
- Part D models, all free, all run locally on the CPU, and all downloaded once from the Hugging Face hub:
  - Language model: Qwen/Qwen2.5-0.5B-Instruct in float32, with greedy decoding.
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions).
  - Re-ranker: cross-encoder/ms-marco-MiniLM-L6-v2.
  - Retrieval index: ChromaDB, stored on disk in `chroma_store/` (git-ignored; rebuild it with `scripts/partD_build_index.py`).
- Language model backend: `CAPSTONE_LLM=stub` forces the deterministic stub (keyword triage, top retrieved policy text returned
  verbatim, overlap-based judge). The default, `auto`, also falls back to the stub if Qwen cannot load. The reported Part D figures
  use the real Qwen model. Its outputs are cached in `.cache/llm_cache.json` (git-ignored). The first Part D run on a CPU takes
  about an hour, and reruns are fast.

```bash
python -m venv .venv            # or: uv venv --python 3.12 .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce everything (run from the repository root, in this order)

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `[A] DONE - cleaned rows 11,960; train 9,568; test 2,392` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` (about 7 to 12 min on CPU) | `[B1] DONE - FINAL Lasso(alpha=0.01): test RMSE 5.570 (baseline 14.750, 62.2% lower)` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `[B2] DONE - (a) LogReg default: CV PR-AUC 0.2596, threshold 0.10, test cost 5474.5 INR/1000 (vs 7161.4 at 0.5)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` (needs step 4's model) | `[B3] DONE - MLP test PR-AUC 0.3042 vs Stage 2 0.3338; serve Stage 2 model` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `[C] DONE - K=3; best anomaly F1 1.000 ((a) z-score, abs(z) > 3 on order_value_inr); RMSE global 1.175 vs item-based 1.005` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `[D-index] DONE - 18 documents indexed (18 in the corpus)` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` (about 1 hour the first time) | `[D] DONE - triage acc zero/few 0.70/0.88; best retriever hybrid+rerank (MRR 0.863); threshold 0.25; judge accuracy mean 4.75` |

On Windows PowerShell, set the path first with `$env:PYTHONPATH="."` and then run `python scripts/...`.
Every script reads and writes paths relative to the repository root and fixes its random seeds to 42.
The generator keeps its own seed, 2026.

## Data dictionary

### orders.csv (raw, deliberately dirty; 12,400 rows)

| Column | Meaning |
|---|---|
| `order_id` | Order identifier. 12,000 unique values; 400 rows are exact duplicates. |
| `customer_id` | Customer; joins to `customers.csv`. |
| `restaurant_id` | Restaurant; joins to `restaurants.csv`. |
| `order_ts` | Order time stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`. |
| `city` | Customer city, with inconsistent case, stray spaces and the spelling "Bangalore". |
| `items` | Number of items in the basket (25 rows have the impossible value 0). |
| `order_value_inr` | Basket value in Indian Rupees. Some rows are stored as text such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance. Has missing values, and 15 rows hold the impossible value -1.0. |
| `prep_time_min` | Kitchen preparation time in minutes (has missing values). |
| `rider_load` | Orders already assigned to the rider (has missing values). |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` meaning missing. |
| `payment_mode` | `upi`, `card`, `cod` (cash on delivery) or `wallet`. |
| `promo_used` | 1 if a promo code was used, else 0. |
| `delivery_time_min` | Delivery time in minutes; the target of Part B Stage 1 (ETA). |
| `cancelled` | 1 if the order was cancelled, else 0; the target of Part B Stage 2 (about 6.5% positive). |
| `refund_issued` | 1 if a refund was issued. It is recorded **after** the outcome, so it leaks the target and is not a model feature. |

### Other files

| File | Description |
|---|---|
| `restaurants.csv` | 240 restaurants: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | 1,800 customers: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. There are three hidden behavioural segments, used in Part C. |
| `interactions.csv` | A separate rating panel with 19,694 rows: `user_id`, `restaurant_id`, `rating` (1 to 5), about 91.8% sparse. `user_id` is **not** `customers.csv`'s `customer_id`. |
| `tickets.csv` | 600 support tickets: `ticket_id`, `text`, `category` (delivery_delay, refund, wrong_item, payment_failure, food_quality, account). |
| `help_center.json` | 18 help-centre policy documents (`doc_id`, `text`), the retrieval corpus for Part D. |
| `golden_set.json` | 16 questions, each with the `expected_doc_id` that answers it; used to evaluate Part D retrieval. |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket (25 to 39 items, INR 14,000 to 40,000). Used only to score the Part C anomaly detectors. |
| `train.csv`, `test.csv` | Part A output: cleaned orders split 80/20 (seed 42, stratified on `cancelled`), with `is_value_outlier` added. Missing values are kept. |
| `train_imputed.csv`, `test_imputed.csv` | The same split with missing values filled using training-set medians and the training-set weather mode. |

## Repository layout

```
data/      generator, generated data, Part A splits
src/          importable modules: cleaning.py (Part A), features.py (shared leak-free features), costs.py, reporting.py
scripts/      one runnable script per Part/stage: partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py,
              partC_customer_intelligence.py
reports/      one Markdown report per Part/stage
app/          llm.py (Qwen + stub), triage.py, retrieval.py (Chroma, dense, BM25, hybrid, rerank), rag.py, judge.py
guardrails/   input_guard.py (two-level injection check, harmful-content policy), output_guard.py (PII masking, link allow-list)
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
experiments/  experiment_log.csv (Stage 1 runs + one FINAL row)
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
docs/         verification_log.md, decisions.md (model cards follow in Part E)
```

## Part B at a glance

| Model | Choice | Test result |
|---|---|---|
| ETA (Stage 1) | Lasso (alpha 0.01), lowest 5-fold CV RMSE of 13 runs | RMSE 5.57 min vs 14.75 baseline (62% lower; target 30%) |
| Cancellation (Stage 2) | default logistic regression, best CV PR-AUC of 5 approaches (near-tie) | PR-AUC 0.334; at cost threshold 0.10: INR 5,474 per 1,000 orders vs 7,161 at 0.5 |
| Neural challenger (Stage 3) | MLP 64-32 with batch norm, early-stopped at epoch 19 | PR-AUC 0.304, INR 5,594 per 1,000; not served (no reliable gain) |

## Part C at a glance

| Task | Result |
|---|---|
| Segmentation | K = 3 (elbow and Dunn index agree): late-night big spenders 338, occasional light users 842, frequent deal-seekers 620 |
| Anomalies (120 injected) | z-score F1 1.000, IQR F1 0.870, isolation forest (0.01) F1 0.975. The isolation forest is recommended, because the z-score result depends on fragile conditions. |
| Recommender | sparsity 0.918; test RMSE global mean 1.175 vs item-based 1.005 |

## Part D at a glance

| Task | Result (Qwen 2.5 0.5B, local CPU) |
|---|---|
| Ticket triage (100 tickets) | zero-shot accuracy 0.70, few-shot 0.88; 0 invalid outputs |
| Retrieval (16 golden questions) | MRR: dense 0.810, BM25 0.622, hybrid 0.775, hybrid + cross-encoder 0.863 (chosen); Hit Rate@3 0.875 |
| Similarity guardrail | threshold 0.25: answers 16/16 golden questions, refuses 5/8 out-of-scope; the 3 that pass get invented answers |
| Input guard (20 prompts) | combined precision 0.46, recall 0.60; the 0.5B classifier (level 2) is weak |
| Judge vs human (8 answers) | judge mean accuracy 4.75; mean absolute difference from the human grades 2.62, within one point 25% (the judge is far too lenient) |

`prep_time_min` is not used by any model: it is only known after the food is ready (see `docs/decisions.md`, D4).
Model files run code when they are loaded, so only load the ones in this repository, and check their SHA-256 values in the reports first.
