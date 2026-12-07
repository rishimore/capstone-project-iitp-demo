# Design decisions

Each entry gives the decision, the alternatives considered, and the reason. Later Parts follow these decisions.
D9 to D12 (Part E) use the explicit context / decision / consequence form, and a risk register closes the file.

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

## Part E decision records (context / decision / consequence)

## D9. Serve the saved pipelines through the training feature function (Part E)
- **Context.** Training-serving skew happens when the service rebuilds features with its own code, or recomputes
  statistics such as the restaurant frequency counts from live requests.
- **Decision.** The API loads `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` once at start-up, refuses
  to start unless each one's first step is `build_features`, and sends each request through the whole pipeline as a
  one-row DataFrame with the training column names. The frequency counts come from inside the pickled step.
- **Consequence.** API and offline predictions are identical (largest difference 2e-17 on five test rows,
  `tests/api_checks.py`). The service needs `data/restaurants.csv` at run time, because `build_features` joins it.

## D10. Strict request validation instead of serving-time imputation (Part E)
- **Context.** The pipelines can impute missing inputs, but the model card shows that orders with an imputed distance
  have an RMSE of 14 minutes instead of 5.6.
- **Decision.** Every order field is required and range-checked (`items` at least 1, `weather` one of three values,
  known city and payment mode, `promo_used` 0 or 1), and unknown fields such as `prep_time_min` are rejected (422).
- **Consequence.** Clients must send complete orders. A missing weather value from an upstream feed now fails loudly,
  instead of being silently imputed into a worse estimate.

## D11. Prediction logs keep no identifiers (Part E)
- **Context.** Monitoring needs latency, error counts, the flagged share and the prediction distribution. It needs no
  personal data.
- **Decision.** Each log line has six fields only (timestamp, model version, endpoint, prediction, confidence,
  latency). Ids, city, order time, amounts and the request body are never written, not even pseudonymised.
- **Consequence.** The logs are low-risk and can be kept longer and shared with engineers. The cost: a prediction
  cannot be joined to its outcome from the log alone, so outcome monitoring needs a separate, short-lived join key
  (Part E report section 6 (ii)).

## D12. Docker image without the retrieval store, stub language model (Part E)
- **Context.** `chroma_store/` is git-ignored and absent from the build context, and Qwen (about 2 GB in float32) is
  too heavy for a small serving container.
- **Decision.** The image installs the CPU-only torch build, sets `CAPSTONE_LLM=stub`, and does not ship the Chroma
  store. Without it, `/support/ask` returns the refusal string with `refused: true`, while the input guard still runs.
- **Consequence.** The container serves both prediction endpoints in full. The support assistant runs in full only
  locally, after `scripts/partD_build_index.py`. A production image would mount or bake in the index.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation / owner action |
|---|---|---|---|---|
| R1 | Input drift (for example longer distances, a rainy season) degrades the ETA | medium | high | Weekly PSI and KS (`mlops/drift.py`); retraining rule in the Part E report |
| R2 | Training-serving skew from a code change in features | low | high | One `build_features` inside the pickle (D9); `tests/api_checks.py` equality check before every release |
| R3 | A bad retrain is released (constant column, broken target, weaker model) | medium | high | `mlops/pipeline_gates.py` blocks the release with a non-zero exit |
| R4 | Unequal flagging across cities (selection ratio 0.69) | medium | medium | Quarterly per-city recall and FPR; per-city threshold only with a documented reason |
| R5 | Personal data leaks into logs or support answers | low | high | Six-field logs (D11); output guard masks emails, cards and phones and removes links |
| R6 | Prompt injection gets past the support assistant | medium | medium | Two-level input guard; level 2 (0.5B model) is weak, so keyword level 1 stays on; refusal by default |
| R7 | Wrong cost assumptions (INR 120 / 15 / 60) give a wrong threshold or bands | medium | medium | Re-run the cost sweep when finance updates the costs; thresholds are stored in config, not code |
| R8 | Results do not transfer from synthetic to real data | high | high | Re-measure every metric on real data before any use; no real decisions on this system |
