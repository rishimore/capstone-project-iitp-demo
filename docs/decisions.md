# Design decisions

Each entry gives the decision, the alternatives considered, and the reason. Later Parts follow these decisions.

## D1. Python 3.12 environment on Windows (Part A)
The machine's default interpreter is Python 3.14, which the brief does not support. A Python 3.12.13 virtual environment was
created with `uv`, and every library is pinned exactly in `requirements.txt`. PyTorch is the CPU wheel.

## D2. Timestamps parsed per format (Part A)
`order_ts` comes in two text formats. Each format is matched by a regular expression and parsed with its own explicit
`format=` string. `format="mixed"` would silently swap day and month for day-first dates with a day of 12 or less.

## D3. Outliers flagged, not removed (Part A)
Order values outside the training-set IQR fences are flagged (`is_value_outlier`) and kept. The extreme baskets are real
events that Part C must detect. The flag is not a model feature (it duplicates `order_value_inr`).

## D4. `prep_time_min` excluded, `rider_load` kept (Part B, all stages; Part E serving)
- **`prep_time_min` is excluded.** It is the kitchen's actual preparation time, which is only known once the food is ready, not
  when the customer sees the estimate or when the order is placed. Using it would inflate offline accuracy and fail at serving
  time. The restaurant's historical average `avg_prep_min` (from `restaurants.csv`) is joined as the order-time proxy.
- **`rider_load` is kept.** The number of orders already assigned to the rider is a live dispatch value available
  at order time.
- Consequence: the serving API in Part E accepts `rider_load` and does not accept `prep_time_min`.

## D5. Leaky columns (Part B)
`refund_issued` (written after the outcome; 1 for every cancellation) and `delivery_time_min` (exists only after delivery) are
never features of the cancellation model. Stage 2 shows the leak with numbers: test ROC-AUC 0.998 when they are included.
`cancelled` and `refund_issued` are never ETA features either.

## D6. One feature function, one code path (Part B)
`src/features.py::build_features(df, freq_counts)` is the first step of every saved pipeline, as
`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`. The restaurant frequency counts are computed once from
the training set and travel inside the pickle. Linear models use `OneHotEncoder(drop="first")` (full-rank design, verified);
tree models keep the full one-hot encoding. `distance_band` uses the same 3 km / 7 km cut points as the Stage 1 error analysis.

## D7. Model selection rules (Part B)
- ETA: the lowest mean 5-fold CV RMSE on the training set chooses the final model. The test set is evaluated once, in the FINAL row.
- Cancellation: the highest mean stratified 5-fold CV PR-AUC chooses the approach, even in a near-tie (reported as such).
- Threshold: minimum business cost (FN INR 120, FP INR 15) on training out-of-fold probabilities. For the MLP: on its validation part.

## D8. Neural challenger is not served (Part B Stage 3)
The MLP does not beat the logistic-regression champion on test PR-AUC or cost, and the paired-bootstrap intervals include
zero. The champion is simpler to run (scikit-learn only) and easier to explain, so Part E serves the Stage 2 pipeline with
the threshold saved in `models/cancel_threshold.json`.
