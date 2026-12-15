# Model card: cancellation risk

| Field | Value |
|---|---|
| Model | Logistic regression (scikit-learn defaults) inside a pipeline: `build_features` -> imputation, scaling, one-hot -> logistic regression |
| Files | `models/cancel_pipeline.joblib` (API version `cancel-logisticregression@sha256:34642ed47488`) and `models/cancel_threshold.json` (0.10) |
| Target | `cancelled` (1 if the order was cancelled; 6.5% of training orders) |
| Built by | `scripts/partB_cancel.py` (Part B Stage 2), seed 42 |
| Served by | `POST /predict/cancel-risk` in `app/main.py` (probability, flag at the saved threshold) |

## Intended use
- Score an order at the moment it is placed, so operations can send a proactive confirmation message (or, in the
  high band of the oversight policy, ask a person to call) before a rider is dispatched to an order that is likely to
  be cancelled.
- The flag triggers a contact by a person or a message, never an automatic action. The model must not cancel an order,
  refuse service, change prices or payment options, or rate customers.
- Scope: the five synthetic cities and the 240 restaurants of the generator. Synthetic data only.

## Training data
- The same 9,568 training orders as the ETA model (`data/train.csv`), with the same order-time features
  (see `docs/model_card_eta.md`).
- Excluded as leaks (decision D5): `refund_issued` (written after the outcome; 1 for every cancellation) and
  `delivery_time_min` (exists only after delivery). With them the test ROC-AUC would be 0.998, a leak and not skill.
- Choice: highest mean stratified 5-fold CV PR-AUC of five approaches (0.2596). This was a near-tie with a class-weighted
  random forest (0.2530), within one fold standard deviation.
- Threshold 0.10: the lowest expected cost on training out-of-fold probabilities, with a missed cancellation costing
  INR 120 and an unnecessary confirmation INR 15.

## Metrics
Test set: 2,392 orders, 157 cancellations (positive rate 0.066).

| Metric | Value |
|---|---|
| PR-AUC | 0.334 (no-skill 0.066) |
| ROC-AUC | 0.808 |
| At threshold 0.10: recall / precision | 0.580 / 0.209 |
| Expected cost at 0.10 | INR 5,474 per 1,000 orders (INR 7,161 at the default 0.5) |

By segment (test set, threshold 0.10):

| City | Orders | Cancellations | PR-AUC | Selection rate | Recall (TPR) | FPR | Precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.230 | 0.189 | 0.545 | 0.165 | 0.184 |
| Delhi | 450 | 25 | 0.375 | 0.153 | 0.520 | 0.132 | 0.188 |
| Hyderabad | 426 | 29 | 0.458 | 0.176 | 0.690 | 0.139 | 0.267 |
| Mumbai | 525 | 29 | 0.296 | 0.223 | 0.655 | 0.198 | 0.162 |
| Pune | 473 | 41 | 0.430 | 0.163 | 0.512 | 0.130 | 0.273 |

Fairness measures across cities: demographic parity difference 0.070, equal-opportunity difference 0.178, selection
ratio 0.69 (below 0.80, flagged). See the Part E report, section 6 (i).

| Payment mode | Orders | Cancellations | PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| card | 466 | 23 | 0.207 | 0.478 | 0.193 |
| cod | 482 | 63 | 0.476 | 0.794 | 0.225 |
| upi | 1,227 | 62 | 0.262 | 0.452 | 0.200 |
| wallet | 217 | 9 | 0.166 | 0.222 | 0.118 |

| Weather | Orders | Cancellations | PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| clear | 1,670 | 102 | 0.299 | 0.549 | 0.206 |
| rain | 492 | 25 | 0.279 | 0.440 | 0.180 |
| heavy_rain | 184 | 28 | 0.492 | 0.821 | 0.235 |

## Limitations
- False positives: With a PR-AUC of 0.33, roughly 4 out of 5 flagged orders do not result in cancellation. A flag should trigger a low-cost confirmation check, not be treated as proof that a customer will cancel.
- Small segment samples: Segment-level results are based on only 9–63 cancellations, so observed recall differences of 0.1–0.2 may reflect statistical noise rather than genuine performance gaps.
- Cost-dependent threshold: The 0.10 threshold assumes a ₹120 cost for a missed cancellation and ₹15 per confirmation message. If these costs change, the threshold should be recalculated.
- Uncalibrated probabilities: The model can rank orders by cancellation risk, but its predicted probabilities should not be interpreted as exact likelihoods; for example, a score of 0.30 does not necessarily mean a 30% cancellation probability.
- Synthetic and limited data: The model was trained on synthetic data from one period, so its performance may not generalise to real-world conditions. Confirmation messages also influence customer behaviour, creating a feedback effect that can change the data used for future training.

## Ethical considerations
- Payment-mode fairness: COD customers receive more flags (recall 0.79), and payment mode may act as a proxy for income. The model must not automatically restrict COD or penalise customers; monitor outcomes across payment groups and investigate unfair differences.
- City-level fairness: The selection ratio of 0.69 is below the 0.80 rule of thumb, while Mumbai has the highest false-alarm rate (0.20) despite the lowest cancellation rate. Monitor city-level recall and false alarms, investigate persistent disparities, and evaluate any threshold changes carefully.
- Human oversight: Risk flags should guide proportionate actions, not make decisions automatically. Confirmation messages and calls should remain subject to human review, and staff must be able to override every flag; the model must never independently cancel orders or restrict customer options.
- Privacy and data minimisation: The model does not use customer IDs, and prediction logs contain no identifiers. Preserve this approach, restrict access to evaluation data, and avoid introducing identifiable information unless it is genuinely necessary.
