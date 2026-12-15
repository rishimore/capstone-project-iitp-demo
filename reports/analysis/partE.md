# Part E - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partE_serving_report.py puts each section below into reports/partE_serving_and_responsible_ai.md.
  Edit THIS file, not the report.
- Write under the "## name" heading, below the comment. Do not rename headings.
- An empty section keeps the script's default text. The script prints e.g. "own-words analysis: 3/8 sections".
- Type numbers yourself or write {name}; available values: {p50}, {p95}, {p99} (latency in ms, measured on each
  run, so they change slightly), {selection_ratio} = 0.69, {three_band_cost} = 6,058, {two_band_cost} = 5,474.
- Run:  PYTHONPATH=. python scripts/partE_serving_report.py   (about 15 seconds)
- The two model cards (docs/model_card_eta.md, docs/model_card_cancel_risk.md) are plain files: their
  "Limitations" and "Ethical considerations" sections are edited directly.
-->

## minority_floor
<!--
Section 3 (release gates). The data-quality gate blocks a release if the minority class share is below a floor
(default 5%). Why is that floor a parameter instead of a fixed rule? (Cancellations are 6.5%; fraud is rarer.)
-->
The minimum minority-class share should be adjustable because different use cases have naturally different class distributions; a fixed 5% floor could unnecessarily block a good fraud model when fraud occurs in only 0.5% of transactions. Setting the threshold per use case allows release checks to account for the real-world rarity of the target class while still preventing models from being trained on insufficient minority-class data.

## p99
<!--
Section 4, after the latency table. Why does the P99 latency (slowest 1% of requests) matter more than the
average for a real service?
-->
P99 matters because the average can hide slow requests that make some customers wait much longer than expected. Since one session involves many requests, even a small percentage of slow responses can affect the overall user experience, causing delays and making the service feel unreliable.

## drift_reading
<!--
Section 5, after the two drift tables. Real test set: no drift (largest PSI 0.0031). Shifted copy (distance +4 km,
more heavy rain): distance_km PSI 4.89 (KS 0.62), weather PSI 0.233; other inputs unchanged.
Rule of thumb: PSI < 0.1 no drift, 0.1-0.2 moderate, > 0.2 significant. What do the results show? Why rely on
PSI more than the KS p-value when there are 2,392 rows?
-->
The real test set shows no meaningful drift, with all PSI values below 0.01, while the shifted copy shows significant drift in distance (PSI 4.89) and moderate-to-significant drift in weather (PSI 0.233), so the check detected the injected shift without falsely flagging the unchanged real data. PSI is more useful here because it measures the size of the distribution change, whereas the KS test's p-value can become statistically significant for very small shifts when the sample size is large.

## retraining_rule
<!--
Section 5 ("Retraining rule." is added for you). State YOUR rule: when should the models be retrained
(which PSI level, for how long?), on which data, and what must the new model pass before it replaces the old
one? Should a drop in live accuracy also trigger retraining even without input drift?
-->
Retrain if any important feature has PSI above 0.2 for one consecutive week, or PSI between 0.1 and 0.2 for three consecutive weeks, using the most recent 8 weeks of labelled data. Before replacing the current model, the new model must pass all three release gates (data quality, model performance and output checks) and perform at least as well as the existing model on a holdout test set. Retraining should also be triggered if live ETA error or cancellation cost per 1,000 orders rises beyond an agreed threshold for a sustained period, even when no input drift is detected.

## fairness_interpretation
<!--
Section 6 (i) ("Interpretation." is added for you). Cancel-risk flags by city at threshold 0.10:
selection rate 0.15 (Delhi) to 0.22 (Mumbai) -> selection ratio 0.69 (below the 0.80 rule of thumb).
Recall (TPR) 0.51 (Pune) to 0.69 (Hyderabad), but each city has only 25 to 41 cancellations (one standard
error is about 0.10). Mumbai has the LOWEST cancellation rate (0.055) but the HIGHEST false-positive rate (0.20);
Pune has the highest cancellation rate (0.087) but a below-average selection rate.
Is this proven bias or possibly noise? Who is affected, and why does city matter (proxy for income/community)?
-->
This is a potential fairness concern, not proven bias, because each city has only 25–41 cancellations and the observed recall differences could partly be statistical noise. Mumbai customers are flagged most often and face the highest false-alarm rate (0.20), despite Mumbai having the lowest actual cancellation rate (0.055), while Pune has the highest cancellation rate (0.087) but a lower flagged share (0.16). It still deserves monitoring because city may act as a proxy for income or community, and the selection ratio of 0.69 is below the 0.80 rule of thumb, potentially causing customers in some cities to be treated differently.

## fairness_mitigation
<!--
Section 6 (i) ("Mitigation and trade-off." is added for you). What would you do about the city gaps, and what
does that fix cost? (Idea: monitor recall per city; per-city thresholds - but those mean more messages to some
customers and treat identical orders differently by location.)
-->
I would monitor recall and false-alarm rates across cities over time and investigate the causes before changing the model; if a persistent gap is confirmed, I would evaluate per-city thresholds as a possible equal-opportunity measure. The trade-off is that a lower threshold may catch more cancellations but also generate more unnecessary confirmation messages at ₹15 each, while treating identical orders differently by city. Any change should document the evidence, business justification, customer impact, additional cost, and reasons for using different thresholds, with regular reviews to ensure the disparity is reduced without creating unacceptable harm.

## privacy_decision
<!--
Section 6 (ii) ("Decision: prediction logs store no identifiers at all." is added for you). Why should the
prediction log keep NO customer_id or order_id - not even a pseudonymised one? Why leave out order time, city
and amount too (quasi-identifiers)? If predictions must later be joined to outcomes, how could that be done
safely?
-->
Storing no customer or order identifiers reduces the risk of linking prediction logs to individuals, and monitoring only needs aggregate information such as prediction rates, confidence, latency and model version. Time, city and amount are also excluded because, especially when combined, they could act as quasi-identifiers and reveal someone's identity. If predictions need to be matched to outcomes for evaluation, use a random per-request ID stored separately in a restricted outcome table, then delete the ID and mapping after evaluation is complete.

## oversight_cost
<!--
Section 6 (iv), after the band table. Three bands: low (< 0.10) no action; medium (0.10-0.33) confirmation
message (INR 15); high (>= 0.33) human call (INR 60). Per 1,000 orders: about 818 / 155 / 28 orders; the high band
has a 53% cancellation rate. This three-band policy costs INR 6,058 per 1,000 against INR 5,474 for messaging
everyone above 0.10. Is the human call worth the extra cost (what would a pilot need to show)? What does the
model decide by itself, and what stays with a person?
-->
The human call is not yet proven worth its extra ₹584 per 1,000 orders; a pilot should demonstrate that calls prevent enough additional cancellations compared with confirmation messages to justify the extra cost. The model only estimates cancellation risk and assigns an action band, while a human makes the final decision, can override every flag, and retains control over whether an order is cancelled or the customer's options are changed.
