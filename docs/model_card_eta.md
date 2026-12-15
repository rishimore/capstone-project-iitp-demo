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
- Long-distance orders: Prediction errors increase with distance, so ETAs for longer trips are less reliable.
- Missing distance data: When distance is unavailable, RMSE rises to 14.08 minutes, roughly 2.5 times the overall error, so these predictions should be treated with caution. The API therefore requires `distance_km`: a request without it is rejected rather than used for a prediction.
- City-level variation: Pune has around 15% higher prediction error than other cities, and the cause has not yet been investigated.
- Uncertainty estimates: The API gives every order the same ±8.9-minute range, which may understate uncertainty for long trips and overstate it for short trips.
- Real-world conditions and model complexity: The model is linear and trained on synthetic data, so it may not capture complex patterns or real-world factors such as traffic, festivals and restaurant queues, despite trees not outperforming it in testing.

## Ethical considerations
- Customer fairness: Less accurate ETAs for long trips or particular cities, such as Pune, may disadvantage those customers. Monitor prediction errors across cities and distance ranges, investigate persistent gaps and communicate uncertainty honestly.
- Rider accountability: ETAs must not be used to rate, penalise or punish riders because the model cannot distinguish rider delays from restaurant preparation, weather or workload. Rider performance should be assessed separately using appropriate evidence.
- Privacy: The model does not use customer IDs, and prediction logs contain no personal identifiers. Maintain this data-minimisation approach and avoid adding identifiable information unless strictly necessary.
- Location-based discrimination: City is a model input and could act as a proxy for income or community. Monitor city-level outcomes for unfair differences and document the justification and impact of any location-based model decisions.
