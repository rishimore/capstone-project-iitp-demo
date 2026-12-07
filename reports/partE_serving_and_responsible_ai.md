# Part E - Serving, MLOps, monitoring and responsible AI

Synthetic data only. The service is `app/main.py`; the checks are `tests/api_checks.py`; the gates, drift checks and metrics live in `mlops/`. Raw command output is in `docs/verification_log.md`. This file is written by `scripts/partE_serving_report.py` (seed 42).

## 1. API

| Endpoint | Returns |
|---|---|
| `GET /` | welcome message |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions (file SHA-256 prefix), request fields, feature lists, threshold |
| `GET /metrics` | counters, gauge and latency percentiles (section 4) |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag` (probability >= saved threshold), `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails` (injection levels, harmful-content category, similarity-threshold decision, output-guard actions) |

Request bodies are Pydantic models: `items` 1 to 50, `weather` one of `clear` / `rain` / `heavy_rain` (a missing weather is rejected), `city` one of the five cleaned cities, `payment_mode` one of four values, `promo_used` 0 or 1, and unknown fields are rejected, so `prep_time_min` cannot be sent (decision D4). Both pipelines are loaded once in the start-up (lifespan) handler, which also refuses to start if either pipeline's first step is not `build_features`. The request becomes a one-row DataFrame with the training column names and goes through the whole saved pipeline, so the restaurant frequency counts used are the training-set counts stored inside the pickled `FunctionTransformer`.

`/support/ask` runs: injection check (levels 1 and 2) -> harmful-content policy -> similarity threshold (0.25, from `models/rag_config.json`) -> hybrid + re-rank retrieval and generation -> output guard (PII masking and link allow-list). If `chroma_store/` is absent (as in the Docker image), it returns the refusal string with `refused: true`.

`tests/api_checks.py` result: every endpoint 200, four invalid bodies 422, API equal to the offline pipelines for five complete test rows (the differences printed are at most 2e-17), and the injection attempt refused.

## 2. Packaging

`requirements.txt` pins every package the code imports (FastAPI, Uvicorn and httpx added for Part E) and puts PyTorch's CPU index first as an extra index, so the Linux image installs the CPU build of torch. The `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before copying the code (dependency layers stay cached when only code changes), and runs Uvicorn on `0.0.0.0:8000`. `.dockerignore` keeps the virtual environment, caches, logs, the Chroma store and the Git history out of the build context. The image was built and run on a remote Linux Docker host; the build, run and `/health` evidence is in the verification log.

## 3. Release gates

| gate | check | result | detail |
|---|---|---|---|
| data quality | no missing values after imputation | pass | 0 missing cells in (9568, 30) |
| data quality | exact expected feature count | pass | 30 features, expected 30 |
| data quality | binary target `cancelled` | pass | values [0, 1], missing 0 |
| data quality | no constant feature | pass | none |
| data quality | minority-class share >= 5.00% | pass | 0.0654 |
| model | ETA RMSE >= 30% below baseline | pass | RMSE 5.570 vs baseline 14.750 (62.2% lower) |
| model | no NaN in predicted probabilities | pass | 0 NaN of 2392 |
| model | cancel PR-AUC >= 2 x positive rate | pass | PR-AUC 0.3338 vs 2 x 0.0656 = 0.1313 |
| output | cancel-risk labels only 0 or 1 | pass | labels [0, 1] at threshold 0.1 |
| output | ETA predictions all positive | pass | 0 non-positive of 2392 (min 22.07 min) |

The deliberately failing run (training copy with `rider_load` set to one value) is in the verification log: the data-quality gate names the constant column and the script exits with status 1.

The 5 percent minority-share floor is a parameter (`--min-minority-share`) because a naturally rare event such as fraud or, here, cancellation (6.5%) has a low share by nature, so the floor must be set per use case and relaxed for a genuinely rare target instead of blocking every release of a valid model.

## 4. Structured logging and metrics

Every prediction appends one JSON line to `logs/predictions.jsonl` with exactly six fields: `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence` and `latency_ms`. Confidence means: for the ETA, the half-width of a 90% interval from the cross-validated RMSE (1.645 x 5.41 = 8.89 minutes); for cancel risk, the probability of the predicted class, max(p, 1 - p); for the support assistant, the top retrieval similarity. The request body, order and customer ids, city, timestamp of the order and any key are never written; the report script asserts this on all 200 lines.

`mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and a latency distribution, all exposed at `GET /metrics`.

200 simulated requests (100 complete test rows, each sent to both prediction endpoints, seed 42):

| measured at | requests | P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|---|---|
| server (model call inside the endpoint) | 200 | 32.36 | 54.41 | 71.05 | 35.14 |
| client (full HTTP round trip through the test client) | 200 | 42.32 | 69.09 | 83.62 | 45.45 |

| Metric | Value |
|---|---|
| predictions_total (counter) | 200 |
| errors_total (counter) | 0 |
| flagged share of last 100 cancel-risk predictions (gauge) | 0.1100 |

The P99 matters more than the average because the average hides the slow tail: with many requests per user session, a customer meets a P99-slow response regularly, and service-level targets and time-outs are set on the tail, not the mean.

## 5. Drift

Reference: `data/train.csv` (9,568 rows, 193 with missing weather). (a) `data/test.csv` (2,392 rows, 46 missing weather). (b) the test set with `distance_km` + 4 and 414 rows relabelled to `heavy_rain` (seed 42), from 184 to 598 rows (25%). PSI: 10 reference-quantile bins with duplicate edges dropped (the bins actually used are shown), values outside the reference range counted in the end bins, 1e-4 for empty bins; weather over four categories with missing as its own category. Flags: below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

### (a) train vs test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | n/a (categorical) | n/a | 0.0007 | no drift |

### (b) train vs shifted test

| feature | role | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | n/a (categorical) | n/a | 0.2326 | significant drift |

The unshifted test set shows no drift on any input (largest PSI 0.0031), as expected from a random split. The shifted copy flags `distance_km` (PSI 4.89, KS statistic 0.62): adding 4 km pushes most orders into the top reference bin. Weather reaches PSI 0.233, also above 0.2, because heavy rain triples. The other inputs are unchanged, so their values match table (a). `prep_time_min` is monitored even though it is not a model feature: a change in kitchen times would still move delivery times. With 2,392 rows the KS test rejects at a very small shift, so the PSI bands, not the p-value, drive the action.

**Retraining rule.** If any model feature shows PSI above 0.2 in a weekly window, or stays between 0.1 and 0.2 for three weeks in a row, we retrain on the most recent 12 weeks and promote the new model only if it passes all three release gates. Independently, if the live ETA RMSE or the cancel-risk cost per 1,000 orders (measured when outcomes arrive) worsens by more than 10% against the release value, we retrain even without input drift.

## 6. Responsible AI

### (i) Fairness by city (threshold 0.10, test set)

| city | orders | actual cancellations | flagged | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 98 | 0.1892 | 0.5455 | 0.1649 | 0.1837 |
| Delhi | 450 | 25 | 69 | 0.1533 | 0.5200 | 0.1318 | 0.1884 |
| Hyderabad | 426 | 29 | 75 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 117 | 0.2229 | 0.6552 | 0.1976 | 0.1624 |
| Pune | 473 | 41 | 77 | 0.1628 | 0.5122 | 0.1296 | 0.2727 |

| Measure | Value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.0695 |
| equal-opportunity difference (max - min TPR) | 0.1775 |
| selection ratio (min / max selection rate) | 0.6880 |
| flag (selection ratio below 0.80) | yes |

**Interpretation.** The selection ratio is 0.69 (Delhi lowest, Mumbai highest), so it is below the 0.80 rule of thumb. The true-positive rate ranges from 0.51 (Pune) to 0.69 (Hyderabad). These gaps rest on only 25 to 41 cancellations per city, where one standard error of a rate near 0.5 is about 0.10, so most of the TPR gap is within sampling noise and should not be read as a proven bias. The selection rates do not simply follow the actual cancellation rates (Bengaluru 0.064, Delhi 0.056, Hyderabad 0.068, Mumbai 0.055, Pune 0.087; Spearman correlation -0.40): Mumbai has the lowest cancellation rate but the highest false-positive rate, so its customers receive the most unnecessary confirmation messages, while Pune has the highest cancellation rate but a below-average selection rate. City is an input feature, so the score uses location directly; city is not a protected attribute itself but can stand in for income or community, so this pattern is worth watching even though the sample is small.

**Mitigation and trade-off.** Monitor recall per city on a rolling quarter with enough positives, and if a city's recall stays clearly lower, set a per-city threshold so every city reaches the same recall (equal opportunity). The trade-off: the lower threshold in that city sends more confirmation messages to customers who would not have cancelled, raising the INR 15 false-positive cost there, and per-city thresholds treat identical orders differently by location, which must be justified and documented.

### (ii) Privacy

| file | column / key | class | reason |
|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier | names one restaurant (a business, not a person); joins to every order |
| restaurants.csv | cuisine | non-identifying | shared by many restaurants |
| restaurants.csv | rating | non-identifying | aggregate score |
| restaurants.csv | avg_prep_min | non-identifying | aggregate operational value |
| restaurants.csv | price_tier | non-identifying | three values only |
| customers.csv | customer_id | direct identifier | one key per person; links every order and ticket of that customer |
| customers.csv | city | quasi-identifier | location; with the behaviour columns narrows a person down |
| customers.csv | monthly_orders | quasi-identifier | behavioural; rare values single a person out when combined |
| customers.csv | avg_order_value_inr | quasi-identifier | spending profile, close to unique when combined |
| customers.csv | promo_share | quasi-identifier | behavioural habit |
| customers.csv | late_night_share | quasi-identifier | daily routine; sensitive in combination |
| orders.csv | order_id | direct identifier | one order of one person; links to payments, refunds and tickets in a real system |
| orders.csv | customer_id | direct identifier | the person's key |
| orders.csv | restaurant_id | quasi-identifier | where a person eats; with time and city it can identify a household |
| orders.csv | order_ts | quasi-identifier | exact time of a person's activity; strong linker with other data |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | quasi-identifier | exact amount; matchable to a bank or card statement |
| orders.csv | distance_km | quasi-identifier | with the restaurant, approximates the home address |
| orders.csv | prep_time_min | non-identifying | kitchen operation |
| orders.csv | rider_load | non-identifying | dispatch operation |
| orders.csv | weather | non-identifying | shared by everyone in the city at that time |
| orders.csv | payment_mode | non-identifying | four values; not identifying alone |
| orders.csv | promo_used | non-identifying | binary |
| orders.csv | delivery_time_min | non-identifying | operational outcome |
| orders.csv | cancelled | non-identifying | outcome flag |
| orders.csv | refund_issued | non-identifying | outcome flag |
| anomaly_truth.csv | order_id | direct identifier | points to specific orders; joins back to customer_id |
| interactions.csv | user_id | direct identifier | one key per rating-panel member (not customers.csv's customer_id) |
| interactions.csv | restaurant_id | quasi-identifier | a set of rated restaurants is a fingerprint of a person |
| interactions.csv | rating | quasi-identifier | individual taste; rating histories are known to re-identify people |
| tickets.csv | ticket_id | direct identifier | one support contact of one person |
| tickets.csv | text | direct identifier | free text a customer types may contain names, phones, emails or addresses |
| tickets.csv | category | non-identifying | six values |
| help_center.json | doc_id | non-identifying | policy document id |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | expected_doc_id | non-identifying | policy document id |
| golden_set.json | question | non-identifying | evaluation question written by the team |

8 direct identifiers, 12 quasi-identifiers, 18 non-identifying columns or keys. `train.csv`, `test.csv` and the imputed copies are derived from `orders.csv` and inherit its classes (`is_value_outlier` is non-identifying).

**Definitions.** Pseudonymisation replaces an identifier with a stand-in (for example a keyed hash) so the data no longer names the person directly but can be re-linked by whoever holds the key, so it is still personal data. Anonymisation removes or coarsens identifiers and quasi-identifiers so that nobody, with any reasonable means, can link a record back to a person, so it is no longer personal data.

**Decision: prediction logs store no identifiers at all.** Monitoring (latency, error counts, flagged share, drift of the prediction) needs none of them, so storing even a pseudonymised `customer_id` or `order_id` would add re-identification risk without a purpose (data minimisation). Order time, city and amount are quasi-identifiers and are left out for the same reason. If outcome-based monitoring later needs to join a prediction to its outcome, the join should use a random per-request id that is stored only alongside the outcome table and deleted after the evaluation window, not a customer key.

### (iii) Documentation

- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`: intended use, training data, metrics overall and by segment (tables below), limitations, ethical considerations.
- `docs/decisions.md`: decision records D1 to D12 (D9 to D12 for Part E in context / decision / consequence form) and a risk register.

ETA test metrics: RMSE 5.570, MAE 4.154 minutes.

| city | orders | RMSE | MAE | mean bias (pred - actual) |
|---|---|---|---|---|
| Bengaluru | 518 | 5.322 | 4.119 | 0.000 |
| Delhi | 450 | 5.418 | 4.019 | -0.198 |
| Hyderabad | 426 | 5.421 | 3.884 | 0.059 |
| Mumbai | 525 | 5.415 | 4.092 | -0.207 |
| Pune | 473 | 6.241 | 4.632 | 0.305 |

| distance_band | orders | RMSE | MAE | mean bias (pred - actual) |
|---|---|---|---|---|
| long | 330 | 6.305 | 4.950 | -0.193 |
| medium | 1,021 | 4.957 | 3.956 | 0.162 |
| short | 950 | 4.350 | 3.487 | -0.119 |
| unknown | 91 | 14.076 | 10.447 | -0.189 |

| weather | orders | RMSE | MAE | mean bias (pred - actual) |
|---|---|---|---|---|
| clear | 1,670 | 5.602 | 4.109 | -0.013 |
| heavy_rain | 184 | 5.082 | 4.063 | 0.415 |
| missing | 46 | 6.469 | 5.064 | -2.518 |
| rain | 492 | 5.544 | 4.255 | 0.068 |

Cancel-risk test metrics: PR-AUC 0.3338, recall 0.580 and precision 0.209 at threshold 0.10, cost INR 5,474.5 per 1,000 orders.

| weather | orders | cancellations | PR-AUC | recall at threshold | precision at threshold |
|---|---|---|---|---|---|
| clear | 1,670 | 102 | 0.299 | 0.549 | 0.206 |
| heavy_rain | 184 | 28 | 0.492 | 0.821 | 0.235 |
| missing | 46 | 2 | 0.538 | 0.500 | 0.200 |
| rain | 492 | 25 | 0.279 | 0.440 | 0.180 |

| payment_mode | orders | cancellations | PR-AUC | recall at threshold | precision at threshold |
|---|---|---|---|---|---|
| card | 466 | 23 | 0.207 | 0.478 | 0.193 |
| cod | 482 | 63 | 0.476 | 0.794 | 0.225 |
| upi | 1,227 | 62 | 0.262 | 0.452 | 0.200 |
| wallet | 217 | 9 | 0.166 | 0.222 | 0.118 |

### (iv) Human oversight

The band edges come from the Part B Stage 2 cost sweep on the training out-of-fold probabilities (stratified 5-fold, seed 42). With the message cost (false positive INR 15, missed cancellation INR 120) the sweep gives 0.10, the saved threshold. The same sweep with the cost of a human call (assumed INR 60) in place of the message gives 0.33: above it a call pays for itself in expectation. Volumes and rates are measured on the test set and scaled to 1,000 orders.

| band | probability range | action | orders per 1,000 | cancellation rate in band | cancellations per 1,000 | contact cost INR per 1,000 | cost of unflagged cancellations INR per 1,000 |
|---|---|---|---|---|---|---|---|
| low | 0.00 to 0.10 | no action | 817.73 | 0.03 | 27.59 | 0.00 | 3,311.04 |
| medium | 0.10 to 0.33 | proactive confirmation message | 154.68 | 0.15 | 23.41 | 2,320.23 | 0.00 |
| high | 0.33 to 1.00 (incl.) | human support call | 27.59 | 0.53 | 14.63 | 1,655.52 | 0.00 |

Per 1,000 orders the three-band policy spends INR 3,976 on contacts and leaves INR 3,311 of expected cost in unflagged cancellations. In Part B's accounting (a miss costs INR 120, an unnecessary contact its own cost) it costs INR 6,058 per 1,000 against INR 5,474 for the two-band, message-only policy. The difference is the price of calling the high band instead of messaging it, and is worth paying only if a call prevents clearly more cancellations than a message, which the cost model does not measure and a pilot would have to confirm. Calls cost four times a message, so they are kept for the 28 highest-risk orders per 1,000, where about 53% of orders are actually cancelled. A person makes the call and decides what to do; the model never cancels an order or changes a customer's options on its own, and every flag can be overridden.

