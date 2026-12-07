# Model card: delivery-time estimate (ETA)

| Field | Value |
|---|---|
| Model | Lasso regression (alpha 0.01) inside a scikit-learn pipeline: `build_features` -> imputation, scaling, one-hot -> Lasso |
| File | `models/eta_pipeline.joblib` (API version `eta-lasso@sha256:69a8827ae45e`, the first 12 hex digits of the file's SHA-256) |
| Target | `delivery_time_min` (minutes from order to delivery) |
| Built by | `scripts/partB_eta.py` (Part B Stage 1), seed 42 |
| Served by | `POST /predict/eta` in `app/main.py` |

## Intended use
- Show the customer an estimated delivery time when they place an order, and give operations an expected duration for
  dispatch planning.
- An estimate for one order at order time. It is **not** a promise, not a rider performance measure, and not a basis for
  penalties, refunds or pay.
- Scope: the five synthetic cities (Bengaluru, Mumbai, Delhi, Hyderabad, Pune), distances up to about 15 km, the 240
  restaurants in `restaurants.csv`. Only synthetic data has been seen; no real deployment is implied.

## Training data
- 9,568 cleaned orders (`data/train.csv`, 80% stratified split of the 11,960 cleaned orders, seed 42), synthetic, from
  `data/generate_data.py` (seed 2026). Cleaning is documented in `reports/partA_data_audit.md`.
- Inputs at order time: restaurant (joined to cuisine, rating, historical average prep time, price tier), order hour
  (peak flag, sine and cosine), city, items, order value, distance, rider load, weather, payment mode, promo flag,
  restaurant order frequency (training counts), distance x rain, distance band.
- Excluded on purpose: `prep_time_min` (actual kitchen time, only known after the food is ready; decision D4),
  `cancelled` and `refund_issued` (outcomes).
- Missing values are imputed inside the pipeline with training medians or modes. The API requires every input, so
  serving never relies on imputation.

## Metrics
Test set: 2,392 orders, evaluated once.

| Metric | Value |
|---|---|
| RMSE | 5.57 min (mean baseline 14.75; 62.2% lower) |
| MAE | 4.15 min |
| R squared | 0.857 |
| 5-fold CV RMSE (training) | 5.41 +/- 0.16 |

By segment (test set):

| City | Orders | RMSE | MAE | Mean bias (pred - actual) |
|---|---|---|---|---|
| Bengaluru | 518 | 5.32 | 4.12 | 0.00 |
| Delhi | 450 | 5.42 | 4.02 | -0.20 |
| Hyderabad | 426 | 5.42 | 3.88 | 0.06 |
| Mumbai | 525 | 5.42 | 4.09 | -0.21 |
| Pune | 473 | 6.24 | 4.63 | 0.31 |

| Distance band | Orders | RMSE | MAE |
|---|---|---|---|
| short (up to 3 km) | 950 | 4.35 | 3.49 |
| medium (3 to 7 km) | 1,021 | 4.96 | 3.96 |
| long (over 7 km) | 330 | 6.31 | 4.95 |
| distance missing (imputed) | 91 | 14.08 | 10.45 |

| Weather | Orders | RMSE | Mean bias |
|---|---|---|---|
| clear | 1,670 | 5.60 | -0.01 |
| rain | 492 | 5.54 | 0.07 |
| heavy_rain | 184 | 5.08 | 0.42 |
| missing (imputed) | 46 | 6.47 | -2.52 |

## Limitations
- Errors grow with distance, and are almost three times larger when distance is missing and imputed. The API therefore
  requires `distance_km`; a client that sends a default value would get the same large errors without any warning.
- Pune's RMSE is about 15% higher than the other cities'. The cause has not been investigated yet.
- A linear model: interactions beyond distance x rain are not captured. Tree and boosting models did not beat it in
  cross-validation (Part B runs R08 to R12; best XGBoost CV RMSE 5.49 against 5.41).
- The 90% interval logged by the API (+/- 8.9 min) uses one global RMSE. It is too narrow for long or missing-distance
  orders and too wide for short ones.
- Synthetic data: real deliveries have traffic, festivals, restaurant queues and rider behaviour the generator does not
  model. All figures must be re-measured on real data before use.
- Drift: a 4 km shift in distance gives PSI 4.9 (Part E report section 5). The retraining rule there applies.

## Ethical considerations
- Customer impact: an estimate that is too optimistic in some cities or for long distances sets wrong expectations for
  those customers. Monitor the error by city and distance band, not only overall.
- Riders: the estimate must not be used to rate or penalise riders. Delays caused by kitchen time, weather and load are
  outside the rider's control, and the model does not separate them.
- Privacy: the model uses no customer identifier. Prediction logs store only the prediction, version, endpoint,
  confidence and latency (Part E section 4).
- City is an input. Location is not a protected attribute itself, but it can be a proxy for income or community, so
  per-city errors are reported in this card.
