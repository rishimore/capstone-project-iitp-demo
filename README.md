# Zomato Order Intelligence Platform (capstone)

Delivery-time, cancellation-risk and support-assistant system, built end to end in one repository.
The scenario is fictional. All data is synthetic and is produced by `data/generate_data.py` (seed 2026).
No real Zomato data, policy or system is involved.

| Part | What it builds | Status |
|---|---|---|
| A | Cleaned, audited, split, documented order data | done: `reports/partA_data_audit.md` |
| B | ETA regression, cancellation-risk classifier, neural challenger | to do |
| C | Customer segments, anomaly detection, recommender | to do |
| D | Support assistant (triage, RAG, guardrails, evaluation) | to do |
| E | API, release gates, monitoring, drift, fairness, docs | to do |

## Environment

- Python **3.12.13**, CPU only, on Windows 11. The environment was created with `uv venv --python 3.12 .venv`.
- Library versions are pinned exactly in `requirements.txt`. Stack: NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1.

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
src/       importable modules (cleaning.py, reporting.py, ...)
scripts/   one runnable script per Part/stage (partA_*.py, ...)
reports/   one Markdown report per Part
docs/      verification_log.md, model cards, decisions.md
```
