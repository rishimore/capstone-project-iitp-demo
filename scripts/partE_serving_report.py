"""Part E: monitoring run, drift, fairness, privacy, human oversight and segment metrics.

    PYTHONPATH=. python scripts/partE_serving_report.py

Writes reports/partE_serving_and_responsible_ai.md and a fresh logs/predictions.jsonl (git-ignored).
API checks and release gates have their own entry points: tests/api_checks.py and mlops/pipeline_gates.py.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops import drift, monitoring, pipeline_gates
from src import costs
from src.features import RAW_INPUT_COLS, distance_band
from src.analysis_text import AnalysisText
from src.reporting import md_kv, md_table

SEED = 42
REPORT = "reports/partE_serving_and_responsible_ai.md"
ANALYSIS = "reports/analysis/partE.md"   # the student's own-words paragraphs
CALL_COST = 60.0          # INR per human support call (assumption: 4 x the INR 15 confirmation message)
LOG_KEYS = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    T = json.load(f)["threshold"]

# ------------------------------------------------------------------ 1. monitoring: 200 simulated requests
print("[E] 1/6 200 simulated requests through the test client")
if os.path.exists(monitoring.LOG_PATH):
    os.remove(monitoring.LOG_PATH)
monitoring.METRICS.reset()
from app.main import app  # noqa: E402  (imported after the log reset on purpose)

sim_rows = test.dropna(subset=RAW_INPUT_COLS).sample(100, random_state=SEED)
client_ms = []
with TestClient(app) as client:
    for _, row in sim_rows.iterrows():
        b = {c: row[c] for c in RAW_INPUT_COLS}
        b.update(restaurant_id=int(b["restaurant_id"]), items=int(b["items"]), promo_used=int(b["promo_used"]))
        for ep in ["/predict/eta", "/predict/cancel-risk"]:
            t0 = time.perf_counter()
            r = client.post(ep, json=b)
            client_ms.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, r.text
    snap = client.get("/metrics").json()
server = monitoring.METRICS.latency_percentiles()
client_pct = {f"p{q}": float(np.percentile(client_ms, q)) for q in (50, 95, 99)}
with open(monitoring.LOG_PATH, encoding="utf-8") as f:
    log_lines = [ln.rstrip("\n") for ln in f]
assert len(log_lines) == 200, len(log_lines)
bad_keys = [ln for ln in log_lines if set(json.loads(ln)) != LOG_KEYS]
assert not bad_keys, bad_keys[:2]
for field in ["customer_id", "order_id", "restaurant_id", "order_ts", "city", "payment_mode"]:
    assert field not in "".join(log_lines), field
lat_tab = pd.DataFrame([
    {"measured at": "server (model call inside the endpoint)", "requests": len(client_ms), **server,
     "mean": float(np.mean(monitoring.METRICS._latencies_ms))},
    {"measured at": "client (full HTTP round trip through the test client)", "requests": len(client_ms),
     **client_pct, "mean": float(np.mean(client_ms))}]).rename(
    columns={"p50": "P50 ms", "p95": "P95 ms", "p99": "P99 ms", "mean": "mean ms"})

# ------------------------------------------------------------------ 2. drift
print("[E] 2/6 drift")
drift_a, drift_b, dinfo, _ = drift.run()


def drift_md(df):
    d = df.rename(columns={"ks_stat": "KS statistic", "ks_p": "KS p-value", "psi": "PSI", "bins": "bins used"})
    d["KS statistic"] = d["KS statistic"].map(lambda v: "n/a (categorical)" if pd.isna(v) else f"{v:.4f}")
    d["KS p-value"] = d["KS p-value"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.4f}")
    return md_table(d, nd=4)


# ------------------------------------------------------------------ 3. fairness by city
print("[E] 3/6 fairness")
p_test = cancel_pipe.predict_proba(test[RAW_INPUT_COLS])[:, 1]
pred = (p_test >= T).astype(int)
y = test["cancelled"].to_numpy()
fair = []
for city, idx in test.groupby("city").groups.items():
    i = test.index.get_indexer(idx)
    yy, pp = y[i], pred[i]
    tp, fp = int(((pp == 1) & (yy == 1)).sum()), int(((pp == 1) & (yy == 0)).sum())
    pos, neg = int(yy.sum()), int((yy == 0).sum())
    fair.append({"city": city, "orders": len(i), "actual cancellations": pos, "flagged": int(pp.sum()),
                 "selection rate": pp.mean(), "TPR (recall)": tp / pos if pos else np.nan,
                 "FPR": fp / neg if neg else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan})
fair = pd.DataFrame(fair).sort_values("city").reset_index(drop=True)
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair["TPR (recall)"].max() - fair["TPR (recall)"].min()
ratio = fair["selection rate"].min() / fair["selection rate"].max()
hi_city = fair.loc[fair["selection rate"].idxmax(), "city"]
lo_city = fair.loc[fair["selection rate"].idxmin(), "city"]
tpr_hi = fair.loc[fair["TPR (recall)"].idxmax(), "city"]
tpr_lo = fair.loc[fair["TPR (recall)"].idxmin(), "city"]
base_rate = test.groupby("city")["cancelled"].mean()
# a rough sampling-noise yardstick for a TPR measured on n positives: one standard error at p = 0.5
min_pos = int(fair["actual cancellations"].min())
se_tpr = float(np.sqrt(0.25 / min_pos))
rate_corr = float(pd.Series(fair["selection rate"].to_numpy()).corr(
    pd.Series(base_rate.reindex(fair["city"]).to_numpy()), method="spearman"))
over_city = fair.loc[fair["FPR"].idxmax(), "city"]
low_rate_city, high_rate_city = base_rate.idxmin(), base_rate.idxmax()

# ------------------------------------------------------------------ 4. privacy
print("[E] 4/6 privacy")
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
PRIVACY = {
    "restaurants.csv": {
        "restaurant_id": (D, "names one restaurant (a business, not a person); joins to every order"),
        "cuisine": (N, "shared by many restaurants"), "rating": (N, "aggregate score"),
        "avg_prep_min": (N, "aggregate operational value"), "price_tier": (N, "three values only")},
    "customers.csv": {
        "customer_id": (D, "one key per person; links every order and ticket of that customer"),
        "city": (Q, "location; with the behaviour columns narrows a person down"),
        "monthly_orders": (Q, "behavioural; rare values single a person out when combined"),
        "avg_order_value_inr": (Q, "spending profile, close to unique when combined"),
        "promo_share": (Q, "behavioural habit"),
        "late_night_share": (Q, "daily routine; sensitive in combination")},
    "orders.csv": {
        "order_id": (D, "one order of one person; links to payments, refunds and tickets in a real system"),
        "customer_id": (D, "the person's key"),
        "restaurant_id": (Q, "where a person eats; with time and city it can identify a household"),
        "order_ts": (Q, "exact time of a person's activity; strong linker with other data"),
        "city": (Q, "location"), "items": (N, "basket size"),
        "order_value_inr": (Q, "exact amount; matchable to a bank or card statement"),
        "distance_km": (Q, "with the restaurant, approximates the home address"),
        "prep_time_min": (N, "kitchen operation"), "rider_load": (N, "dispatch operation"),
        "weather": (N, "shared by everyone in the city at that time"),
        "payment_mode": (N, "four values; not identifying alone"), "promo_used": (N, "binary"),
        "delivery_time_min": (N, "operational outcome"), "cancelled": (N, "outcome flag"),
        "refund_issued": (N, "outcome flag")},
    "anomaly_truth.csv": {
        "order_id": (D, "points to specific orders; joins back to customer_id")},
    "interactions.csv": {
        "user_id": (D, "one key per rating-panel member (not customers.csv's customer_id)"),
        "restaurant_id": (Q, "a set of rated restaurants is a fingerprint of a person"),
        "rating": (Q, "individual taste; rating histories are known to re-identify people")},
    "tickets.csv": {
        "ticket_id": (D, "one support contact of one person"),
        "text": (D, "free text a customer types may contain names, phones, emails or addresses"),
        "category": (N, "six values")},
    "help_center.json": {"doc_id": (N, "policy document id"), "text": (N, "public policy text")},
    "golden_set.json": {"question": (N, "evaluation question written by the team"),
                        "expected_doc_id": (N, "policy document id")},
}
priv_rows = []
for fname, cols in PRIVACY.items():
    path = f"data/{fname}"
    if fname.endswith(".csv"):
        actual = list(pd.read_csv(path, nrows=1).columns)
    else:
        with open(path, encoding="utf-8") as f:
            actual = sorted({k for rec in json.load(f) for k in rec})
    assert sorted(actual) == sorted(cols), (fname, actual)
    for c in actual:
        cls, why = cols[c]
        priv_rows.append({"file": fname, "column / key": c, "class": cls, "reason": why})
priv = pd.DataFrame(priv_rows)
priv_counts = priv["class"].value_counts()

# ------------------------------------------------------------------ 5. human oversight bands
print("[E] 5/6 oversight bands (out-of-fold cost sweeps)")
oof = cross_val_predict(clone(cancel_pipe), train[RAW_INPUT_COLS], train["cancelled"],
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
t_msg, _ = costs.sweep(train["cancelled"], oof)                  # FP cost = INR 15 message (Part B Stage 2)
assert abs(t_msg - T) < 1e-9, (t_msg, T)
saved_fp = costs.COST_FP
costs.COST_FP = CALL_COST
t_call, _ = costs.sweep(train["cancelled"], oof)                 # same sweep, FP cost = INR 60 call
costs.COST_FP = saved_fp
bands = [("low", 0.0, t_msg, "no action", 0.0), ("medium", t_msg, t_call, "proactive confirmation message", 15.0),
         ("high", t_call, 1.0 + 1e-9, "human support call", CALL_COST)]
band_rows = []
for name, lo, hi, action, unit in bands:
    m = (p_test >= lo) & (p_test < hi)
    n, canc = int(m.sum()), int(y[m].sum())
    per1000 = n / len(y) * 1000
    band_rows.append({"band": name, "probability range": f"{lo:.2f} to {min(hi, 1):.2f}" + (" (incl.)" if name == "high" else ""),
                      "action": action, "orders per 1,000": per1000,
                      "cancellation rate in band": canc / n if n else np.nan,
                      "cancellations per 1,000": canc / len(y) * 1000,
                      "contact cost INR per 1,000": per1000 * unit,
                      "cost of unflagged cancellations INR per 1,000": (canc / len(y) * 1000 * 120.0) if unit == 0 else 0.0})
band_df = pd.DataFrame(band_rows)
total_contact = band_df["contact cost INR per 1,000"].sum()
missed_cost = band_df["cost of unflagged cancellations INR per 1,000"].sum()
two_band_cost = costs.cost_per_1000(y, p_test, T)
# same accounting as Part B: a true positive costs nothing, a false positive its contact, a miss INR 120
band_fp = [int(((p_test >= lo) & (p_test < hi) & (y == 0)).sum()) for _, lo, hi, _, _ in bands]
band_fn = int(((p_test < t_msg) & (y == 1)).sum())
three_band_cost = (costs.COST_FN * band_fn + 15.0 * band_fp[1] + CALL_COST * band_fp[2]) / len(y) * 1000

# ------------------------------------------------------------------ 6. segment metrics for the model cards
print("[E] 6/6 segment metrics")
eta_pred = eta_pipe.predict(test[RAW_INPUT_COLS])
seg = test.assign(eta_pred=eta_pred, p=p_test, flag=pred,
                  distance_band=distance_band(test["distance_km"]).astype(str),
                  weather_cat=test["weather"].fillna("missing"))


def eta_seg(col):
    rows = []
    for k, g in seg.groupby(col):
        rows.append({col.replace("_cat", ""): k, "orders": len(g),
                     "RMSE": np.sqrt(mean_squared_error(g["delivery_time_min"], g["eta_pred"])),
                     "MAE": mean_absolute_error(g["delivery_time_min"], g["eta_pred"]),
                     "mean bias (pred - actual)": float((g["eta_pred"] - g["delivery_time_min"]).mean())})
    return pd.DataFrame(rows)


def cancel_seg(col):
    rows = []
    for k, g in seg.groupby(col):
        pos = int(g["cancelled"].sum())
        tp = int(((g["flag"] == 1) & (g["cancelled"] == 1)).sum())
        rows.append({col.replace("_cat", ""): k, "orders": len(g), "cancellations": pos,
                     "PR-AUC": average_precision_score(g["cancelled"], g["p"]) if 0 < pos < len(g) else np.nan,
                     "recall at threshold": tp / pos if pos else np.nan,
                     "precision at threshold": tp / g["flag"].sum() if g["flag"].sum() else np.nan})
    return pd.DataFrame(rows)


eta_overall = {"RMSE": float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_pred))),
               "MAE": float(mean_absolute_error(test["delivery_time_min"], eta_pred))}
seg_tables = {"eta_city": eta_seg("city"), "eta_band": eta_seg("distance_band"), "eta_weather": eta_seg("weather_cat"),
              "cancel_city": cancel_seg("city"), "cancel_weather": cancel_seg("weather_cat"),
              "cancel_payment": cancel_seg("payment_mode")}
cancel_overall = {"PR-AUC": float(average_precision_score(y, p_test)),
                  "recall": float(((pred == 1) & (y == 1)).sum() / y.sum()),
                  "precision": float(((pred == 1) & (y == 1)).sum() / pred.sum()),
                  "cost": two_band_cost}

# ------------------------------------------------------------------ gates (summary for the report)
dq = pipeline_gates.data_quality_gate(train)
mg, ep, pp = pipeline_gates.model_gate(train, test)
og = pipeline_gates.output_gate(ep, pp)
gate_rows = [{"gate": g.name, "check": lbl, "result": "pass" if ok else "FAIL", "detail": det}
             for g in (dq, mg, og) for lbl, ok, det in g.checks]

# ------------------------------------------------------------------ report
dist_b = drift_b.set_index("feature")
dist_a = drift_a.set_index("feature")
L = []
w = L.append
w("# Part E - Serving, MLOps, monitoring and responsible AI\n")
w("Synthetic data only. The service is `app/main.py`; the checks are `tests/api_checks.py`; the gates, drift checks and "
  "metrics live in `mlops/`. Raw command output is in `docs/verification_log.md`. This file is written by "
  "`scripts/partE_serving_report.py` (seed 42).\n")

w("## 1. API\n")
w("| Endpoint | Returns |\n|---|---|\n"
  "| `GET /` | welcome message |\n| `GET /health` | `{\"status\": \"ok\"}` |\n"
  "| `GET /info` | model names, versions (file SHA-256 prefix), request fields, feature lists, threshold |\n"
  "| `GET /metrics` | counters, gauge and latency percentiles (section 4) |\n"
  "| `POST /predict/eta` | `eta_minutes`, `model_version` |\n"
  "| `POST /predict/cancel-risk` | `cancel_probability`, `flag` (probability >= saved threshold), `threshold`, `model_version` |\n"
  "| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails` (injection levels, harmful-content category, "
  "similarity-threshold decision, output-guard actions) |\n")
w("Request bodies are Pydantic models: `items` 1 to 50, `weather` one of `clear` / `rain` / `heavy_rain` (a missing "
  "weather is rejected), `city` one of the five cleaned cities, `payment_mode` one of four values, `promo_used` 0 or 1, "
  "and unknown fields are rejected, so `prep_time_min` cannot be sent (decision D4). Both pipelines are loaded once in "
  "the start-up (lifespan) handler, which also refuses to start if either pipeline's first step is not `build_features`. "
  "The request becomes a one-row DataFrame with the training column names and goes through the whole saved pipeline, so "
  "the restaurant frequency counts used are the training-set counts stored inside the pickled `FunctionTransformer`.\n")
w("`/support/ask` runs: injection check (levels 1 and 2) -> harmful-content policy -> similarity threshold "
  "(0.25, from `models/rag_config.json`) -> hybrid + re-rank retrieval and generation -> output guard (PII masking and "
  "link allow-list). If `chroma_store/` is absent (as in the Docker image), it returns the refusal string with "
  "`refused: true`.\n")
w("`tests/api_checks.py` result: every endpoint 200, four invalid bodies 422, API equal to the offline pipelines for five "
  "complete test rows (the differences printed are at most 2e-17), and the injection attempt refused.\n")

w("## 2. Packaging\n")
w("`requirements.txt` pins every package the code imports (FastAPI, Uvicorn and httpx added for Part E) and puts "
  "PyTorch's CPU index first as an extra index, so the Linux image installs the CPU build of torch. The `Dockerfile` "
  "starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before copying the code "
  "(dependency layers stay cached when only code changes), and runs Uvicorn on `0.0.0.0:8000`. `.dockerignore` keeps "
  "the virtual environment, caches, logs, the Chroma store and the Git history out of the build context. The image was "
  "built and run on a remote Linux Docker host; the build, run and `/health` evidence is in the verification log.\n")

w("## 3. Release gates\n")
w(md_table(pd.DataFrame(gate_rows)))
w("\nThe deliberately failing run (training copy with `rider_load` set to one value) is in the verification log: the "
  "data-quality gate names the constant column and the script exits with status 1.\n")
w("The 5 percent minority-share floor is a parameter (`--min-minority-share`) because a naturally rare event such as "
  "fraud or, here, cancellation (6.5%) has a low share by nature, so the floor must be set per use case and relaxed "
  "for a genuinely rare target instead of blocking every release of a valid model.\n")

w("## 4. Structured logging and metrics\n")
w("Every prediction appends one JSON line to `logs/predictions.jsonl` with exactly six fields: `timestamp`, "
  "`model_version`, `endpoint`, `prediction`, `confidence` and `latency_ms`. Confidence means: for the ETA, the "
  "half-width of a 90% interval from the cross-validated RMSE (1.645 x 5.41 = 8.89 minutes); for cancel risk, the "
  "probability of the predicted class, max(p, 1 - p); for the support assistant, the top retrieval similarity. The "
  "request body, order and customer ids, city, timestamp of the order and any key are never written; the report script "
  "asserts this on all 200 lines.\n")
w("`mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk "
  "predictions that were flagged) and a latency distribution, all exposed at `GET /metrics`.\n")
w(f"200 simulated requests (100 complete test rows, each sent to both prediction endpoints, seed 42):\n")
w(md_table(lat_tab, nd=2))
w("")
w(md_kv([("predictions_total (counter)", snap["predictions_total"]), ("errors_total (counter)", snap["errors_total"]),
         ("flagged share of last 100 cancel-risk predictions (gauge)", snap["cancel_flagged_share_last_100"])],
        headers=("Metric", "Value")))
w("\nThe P99 matters more than the average because the average hides the slow tail: with many requests per user "
  "session, a customer meets a P99-slow response regularly, and service-level targets and time-outs are set on the "
  "tail, not the mean.\n")

w("## 5. Drift\n")
w(f"Reference: `data/train.csv` ({dinfo['train_rows']:,} rows, {dinfo['train_weather_missing']} with missing weather). "
  f"(a) `data/test.csv` ({dinfo['test_rows']:,} rows, {dinfo['test_weather_missing']} missing weather). (b) the test set "
  f"with `distance_km` + 4 and {dinfo['relabelled']} rows relabelled to `heavy_rain` (seed 42), from "
  f"{dinfo['test_heavy_rain']} to {dinfo['heavy_rain_after']} rows (25%). PSI: 10 reference-quantile bins with "
  "duplicate edges dropped (the bins actually used are shown), values outside the reference range counted in the end "
  "bins, 1e-4 for empty bins; weather over four categories with missing as its own category. Flags: below 0.1 no drift, "
  "0.1 to 0.2 monitor, above 0.2 significant drift.\n")
w("### (a) train vs test\n")
w(drift_md(drift_a))
w("\n### (b) train vs shifted test\n")
w(drift_md(drift_b))
w(f"\nThe unshifted test set shows no drift on any input (largest PSI {drift_a['psi'].max():.4f}), as expected from a "
  f"random split. The shifted copy flags `distance_km` (PSI {dist_b.loc['distance_km', 'psi']:.2f}, KS statistic "
  f"{dist_b.loc['distance_km', 'ks_stat']:.2f}): adding 4 km pushes most orders into the top reference bin. Weather "
  f"reaches PSI {dist_b.loc['weather', 'psi']:.3f}, also above 0.2, because heavy rain triples. The other inputs are "
  "unchanged, so their values match table (a). `prep_time_min` is monitored even though it is not a model feature: a "
  "change in kitchen times would still move delivery times. With 2,392 rows the KS test rejects at a very small shift, "
  "so the PSI bands, not the p-value, drive the action.\n")
w("**Retraining rule.** If any model feature shows PSI above 0.2 in a weekly window, or stays between 0.1 and 0.2 for "
  "three weeks in a row, we retrain on the most recent 12 weeks and promote the new model only if it passes all three "
  "release gates. Independently, if the live ETA RMSE or the cancel-risk cost per 1,000 orders (measured when outcomes "
  "arrive) worsens by more than 10% against the release value, we retrain even without input drift.\n")

w("## 6. Responsible AI\n")
w(f"### (i) Fairness by city (threshold {T:.2f}, test set)\n")
w(md_table(fair))
w("")
w(md_kv([("demographic parity difference (max - min selection rate)", dpd),
         ("equal-opportunity difference (max - min TPR)", eod),
         ("selection ratio (min / max selection rate)", ratio),
         ("flag (selection ratio below 0.80)", "yes" if ratio < 0.8 else "no")], headers=("Measure", "Value")))
w(f"\n**Interpretation.** The selection ratio is {ratio:.2f} ({lo_city} lowest, {hi_city} highest), so it is "
  f"{'below' if ratio < 0.8 else 'above'} the 0.80 rule of thumb. The true-positive rate ranges from "
  f"{fair['TPR (recall)'].min():.2f} ({tpr_lo}) to {fair['TPR (recall)'].max():.2f} ({tpr_hi}). These gaps rest on "
  f"only {min_pos} to {int(fair['actual cancellations'].max())} cancellations per city, where one standard error of a "
  f"rate near 0.5 is about {se_tpr:.2f}, so most of the TPR gap is within sampling noise and should not be read as a "
  f"proven bias. The selection rates do not simply follow the actual cancellation rates "
  f"({', '.join(f'{c} {base_rate[c]:.3f}' for c in base_rate.index)}; Spearman correlation {rate_corr:+.2f}): "
  f"{over_city} has {'the lowest' if over_city == low_rate_city else 'a low'} cancellation rate but the highest "
  f"false-positive rate, so its customers receive the most unnecessary confirmation messages, while "
  f"{high_rate_city} has the highest cancellation rate but a below-average selection rate. City is an input feature, "
  "so the score uses location directly; city is not a protected attribute itself but can stand in for income or "
  "community, so this pattern is worth watching even though the sample is small.\n")
w("**Mitigation and trade-off.** Monitor recall per city on a rolling quarter with enough positives, and if a city's "
  "recall stays clearly lower, set a per-city threshold so every city reaches the same recall (equal opportunity). The "
  "trade-off: the lower threshold in that city sends more confirmation messages to customers who would not have "
  "cancelled, raising the INR 15 false-positive cost there, and per-city thresholds treat identical orders differently "
  "by location, which must be justified and documented.\n")

w("### (ii) Privacy\n")
w(md_table(priv))
w(f"\n{priv_counts.get(D, 0)} direct identifiers, {priv_counts.get(Q, 0)} quasi-identifiers, "
  f"{priv_counts.get(N, 0)} non-identifying columns or keys. `train.csv`, `test.csv` and the imputed copies are derived "
  "from `orders.csv` and inherit its classes (`is_value_outlier` is non-identifying).\n")
w("**Definitions.** Pseudonymisation replaces an identifier with a stand-in (for example a keyed hash) so the data no "
  "longer names the person directly but can be re-linked by whoever holds the key, so it is still personal data. "
  "Anonymisation removes or coarsens identifiers and quasi-identifiers so that nobody, with any reasonable means, can "
  "link a record back to a person, so it is no longer personal data.\n")
w("**Decision: prediction logs store no identifiers at all.** Monitoring (latency, error counts, flagged share, drift "
  "of the prediction) needs none of them, so storing even a pseudonymised `customer_id` or `order_id` would add "
  "re-identification risk without a purpose (data minimisation). Order time, city and amount are quasi-identifiers and "
  "are left out for the same reason. If outcome-based monitoring later needs to join a prediction to its outcome, the "
  "join should use a random per-request id that is stored only alongside the outcome table and deleted after the "
  "evaluation window, not a customer key.\n")

w("### (iii) Documentation\n")
w("- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`: intended use, training data, metrics overall and by "
  "segment (tables below), limitations, ethical considerations.\n"
  "- `docs/decisions.md`: decision records D1 to D12 (D9 to D12 for Part E in context / decision / consequence form) "
  "and a risk register.\n")
w(f"ETA test metrics: RMSE {eta_overall['RMSE']:.3f}, MAE {eta_overall['MAE']:.3f} minutes.\n")
w(md_table(seg_tables["eta_city"], nd=3))
w("")
w(md_table(seg_tables["eta_band"], nd=3))
w("")
w(md_table(seg_tables["eta_weather"], nd=3))
w(f"\nCancel-risk test metrics: PR-AUC {cancel_overall['PR-AUC']:.4f}, recall {cancel_overall['recall']:.3f} and "
  f"precision {cancel_overall['precision']:.3f} at threshold {T:.2f}, cost INR {two_band_cost:,.1f} per 1,000 orders.\n")
w(md_table(seg_tables["cancel_weather"], nd=3))
w("")
w(md_table(seg_tables["cancel_payment"], nd=3))

w("\n### (iv) Human oversight\n")
w(f"The band edges come from the Part B Stage 2 cost sweep on the training out-of-fold probabilities (stratified 5-fold, "
  f"seed 42). With the message cost (false positive INR 15, missed cancellation INR 120) the sweep gives {t_msg:.2f}, the "
  f"saved threshold. The same sweep with the cost of a human call (assumed INR {CALL_COST:.0f}) in place of the message "
  f"gives {t_call:.2f}: above it a call pays for itself in expectation. Volumes and rates are measured on the test set "
  "and scaled to 1,000 orders.\n")
w(md_table(band_df, nd=2))
w(f"\nPer 1,000 orders the three-band policy spends INR {total_contact:,.0f} on contacts and leaves "
  f"INR {missed_cost:,.0f} of expected cost in unflagged cancellations. In Part B's accounting (a miss costs INR 120, "
  f"an unnecessary contact its own cost) it costs INR {three_band_cost:,.0f} per 1,000 against INR {two_band_cost:,.0f} "
  "for the two-band, message-only policy. The difference is the price of calling the high band instead of messaging "
  "it, and is worth paying only if a call prevents clearly more cancellations than a message, which the cost model "
  "does not measure and a pilot would have to confirm. Calls cost four times a message, so they are "
  f"kept for the {band_df.loc[2, 'orders per 1,000']:.0f} highest-risk orders per 1,000, where about "
  f"{band_df.loc[2, 'cancellation rate in band']:.0%} of orders are actually cancelled. A person makes the call and "
  "decides what to do; the model never cancels an order or changes a customer's options on its own, and every flag "
  "can be overridden.\n")

# ------------------------------------------------------------------ own-words paragraphs (reports/analysis/partE.md)
OWN = AnalysisText(ANALYSIS)
V = {"p50": f"{server['p50']:.1f}", "p95": f"{server['p95']:.1f}", "p99": f"{server['p99']:.1f}",
     "selection_ratio": f"{ratio:.2f}", "three_band_cost": f"{three_band_cost:,.0f}", "two_band_cost": f"{two_band_cost:,.0f}"}
OWN.replace_paragraph(L, "minority_floor", "The 5 percent minority-share floor", V)
OWN.replace_paragraph(L, "p99", "The P99 matters more than the average", V)
OWN.replace_paragraph(L, "drift_reading", "The unshifted test set shows no drift", V)
OWN.replace_paragraph(L, "retraining_rule", "**Retraining rule.**", V, prefix="**Retraining rule.** ")
OWN.replace_paragraph(L, "fairness_interpretation", "**Interpretation.** The selection ratio", V, prefix="**Interpretation.** ")
OWN.replace_paragraph(L, "fairness_mitigation", "**Mitigation and trade-off.**", V, prefix="**Mitigation and trade-off.** ")
OWN.replace_paragraph(L, "privacy_decision", "**Decision: prediction logs store no identifiers", V,
                      prefix="**Decision: prediction logs store no identifiers at all.** ")
OWN.replace_paragraph(L, "oversight_cost", "the three-band policy spends", V)
print(f"[E] {OWN.summary()}")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print(f"[E] wrote {REPORT}")
print(f"[E] DONE - latency P50/P95/P99 {server['p50']:.1f}/{server['p95']:.1f}/{server['p99']:.1f} ms (server); "
      f"PSI distance_km test {dist_a.loc['distance_km', 'psi']:.4f} vs shifted {dist_b.loc['distance_km', 'psi']:.2f}; "
      f"selection ratio {ratio:.2f}; bands {t_msg:.2f}/{t_call:.2f}")
print("\nFirst 20 lines of logs/predictions.jsonl:")
print("\n".join(log_lines[:20]))
