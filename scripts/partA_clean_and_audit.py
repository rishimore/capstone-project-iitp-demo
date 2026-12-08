"""Part A: clean, validate, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md.  Seed 42 everywhere.

Training-only rule: after the split, every fence, median, mode, skewness, correlation and
test statistic below is computed from the training set. The test set is only *transformed*
(outlier flag and imputation using training values) and saved.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, DAY_FIRST_RE, MISSING_COLS, TS_MAX, TS_MIN, WEATHERS,
                          clean_orders, flag_outliers, impute_train_test, load_raw_orders,
                          parse_order_ts, validate_clean)
from src.analysis_text import AnalysisText
from src.reporting import fmt, md_kv, md_table

SEED = 42
ALPHA = 0.05
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
REPORT = "reports/partA_data_audit.md"
ANALYSIS = "reports/analysis/partA.md"   # the student's own-words paragraphs


def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"


# ------------------------------------------------------------------ 1-3. clean + validate
raw = load_raw_orders()
log = []
clean = clean_orders(raw, log)
validate_clean(clean)
print(f"[A] cleaned row count: {len(clean):,}")
for e in log:
    print(f"[A] step {e['step']:>3}: rows={e['rows']:,}  missing_cells={e['missing_cells']:,}")

# data-quality evidence, measured on the de-duplicated raw rows (before steps 2-4 change them)
dedup = raw.drop_duplicates(keep="first")
q_items0 = int((dedup["items"] == 0).sum())
q_negdist = int((dedup["distance_km"] < 0).sum())
q_missing_cells = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
q_na_text = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
q_missing_rows = int((dedup[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
                      | (dedup["weather"].astype(str).str.strip() == "NA")).sum())
q_dayfirst = int(dedup["order_ts"].astype(str).str.strip().str.match(DAY_FIRST_RE).sum())
q_city = int((~dedup["city"].isin(CITIES)).sum())
q_bangalore = int(dedup["city"].astype(str).str.strip().str.title().eq("Bangalore").sum())
q_text_value = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
ts_all = parse_order_ts(dedup["order_ts"])
q_out_window = int((~ts_all.between(TS_MIN, TS_MAX)).sum())
q_future = int((ts_all > pd.Timestamp.now()).sum())

# ------------------------------------------------------------------ 4. split, outliers, impute
train, test = train_test_split(clean, test_size=0.20, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_out_train, n_out_test = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"[A] split: train={len(train):,} test={len(test):,}  cancel rate train={train.cancelled.mean():.4f} "
      f"test={test.cancelled.mean():.4f}")
print(f"[A] IQR fences on train: [{fences['lower']:.1f}, {fences['upper']:.1f}]  "
      f"outliers flagged train={n_out_train} test={n_out_test}")

miss_tr = int(train[MISSING_COLS].isna().sum().sum())
miss_te = int(test[MISSING_COLS].isna().sum().sum())
train_i, test_i, fill = impute_train_test(train, test)
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
print(f"[A] imputation values (train only): {fill}")
print(f"[A] missing after imputation: train={int(train_i.isna().sum().sum())} test={int(test_i.isna().sum().sum())}")

# ------------------------------------------------------------------ 5. merge + pandas tables
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = (train_i.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
            .merge(cust, on="customer_id", how="left", indicator="_merge_customer"))
n_left_r = int((m["_merge_restaurant"] == "left_only").sum())
n_left_c = int((m["_merge_customer"] == "left_only").sum())
assert n_left_r == 0, "orders with unknown restaurant_id"
assert n_left_c == 0, "orders with unknown customer_id"
assert len(m) == len(train_i), "merge changed the row count"
print(f"[A] merge: rows={len(m):,} left_only restaurant={n_left_r} customer={n_left_c}")

cw = (m.groupby(["city", "weather"])
       .agg(mean_delivery_min=("delivery_time_min", "mean"),
            orders=("order_id", "count"),
            cancel_rate=("cancelled", "mean")))
cw = cw.reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"]))
late_pd = (m.assign(late=m["delivery_time_min"] > 60).groupby("city")["late"].mean() * 100).reindex(CITIES)

# ------------------------------------------------------------------ 6. NumPy re-computation
y = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].to_numpy(dtype=str)
weather_arr = m["weather"].to_numpy(dtype=str)
city_mask = city_arr[None, :] == np.array(CITIES)[:, None]          # (5, n)
weather_mask = weather_arr[None, :] == np.array(WEATHERS)[:, None]  # (3, n)
late_np = (city_mask & (y > 60)[None, :]).sum(axis=1) / city_mask.sum(axis=1) * 100
cell = city_mask[:, None, :] & weather_mask[None, :, :]             # (5, 3, n)
mean_np = (cell * y[None, None, :]).sum(axis=2) / cell.sum(axis=2)
mean_pd = cw["mean_delivery_min"].to_numpy().reshape(len(CITIES), len(WEATHERS))
diff_late = float(np.max(np.abs(late_np - late_pd.to_numpy())))
diff_mean = float(np.max(np.abs(mean_np - mean_pd)))
assert diff_late < 1e-6 and diff_mean < 1e-6, "NumPy and pandas disagree"
print(f"[A] NumPy vs pandas max abs diff: per-city %>60 = {diff_late:.2e}, 5x3 mean matrix = {diff_mean:.2e}")

# ------------------------------------------------------------------ 7. EDA (training set only)
eda = train.copy()  # un-imputed training rows: correlations use pairwise-complete values
skew_rows = []
for c in ["delivery_time_min", "order_value_inr"]:
    s = eda[c].dropna()
    skew_rows.append((c, float(s.skew()), float(np.log(s).skew())))
skew_df = pd.DataFrame(skew_rows, columns=["column", "skewness (raw)", "skewness (log)"])

feat = eda[["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]].copy()
feat["hour_of_day"] = eda["order_ts"].dt.hour
feat["weather_rain"] = (eda["weather"] == "rain").astype(float).where(eda["weather"].notna())
feat["weather_heavy_rain"] = (eda["weather"] == "heavy_rain").astype(float).where(eda["weather"].notna())
feat["payment_cod"] = (eda["payment_mode"] == "cod").astype(float)
corr = feat.corrwith(eda["delivery_time_min"]).rename("pearson_r").to_frame()
corr["abs_r"] = corr["pearson_r"].abs()
corr = corr.sort_values("abs_r", ascending=False)
top3 = corr.head(3)
print("[A] top-3 correlates of delivery_time_min:",
      ", ".join(f"{i} r={r:.3f}" for i, r in top3["pearson_r"].items()))
print("[A] skewness raw->log:", "; ".join(f"{a} {b:.3f}->{c:.3f}" for a, b, c in skew_rows))

dq = pd.DataFrame([
    ("Accuracy", f"items == 0 ({q_items0} rows) and distance_km == -1.0 ({q_negdist} rows)",
     q_items0 + q_negdist, "Step 4: rows removed"),
    ("Completeness", f"empty distance_km / prep_time_min / rider_load ({q_missing_cells} cells) and weather "
     f"stored as the text 'NA' ({q_na_text} rows)", q_missing_rows,
     "Step 2 turns 'NA' into a true missing value; all gaps then imputed after the split (task 4)"),
    ("Consistency", f"order_ts in DD/MM/YYYY ({q_dayfirst} rows); city with wrong case/spaces/'Bangalore' "
     f"({q_city} rows, of which {q_bangalore} 'Bangalore'); order_value_inr stored as 'INR 1,240' text "
     f"({q_text_value} rows)", q_dayfirst + q_city + q_text_value,
     "Step 2 (city) and step 3 (order_value_inr, order_ts)"),
    ("Timeliness", f"timestamps outside 2026-01-01 00:00..2026-04-30 23:59: {q_out_window}; "
     f"timestamps in the future: {q_future}", q_out_window + q_future,
     "none found, 0 rows - no step needed (checked by the assertions after step 4)"),
], columns=["dimension", "defect found in this dataset", "affected rows", "fixed by"])

# ------------------------------------------------------------------ 8. hypothesis tests (imputed train)
ti = train_i
clear_s = ti.loc[ti.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain_s = ti.loc[ti.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_clear = stats.shapiro(clear_s)
sw_rain = stats.shapiro(rain_s)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA
if both_normal:
    t1 = stats.ttest_ind(rain_s, clear_s, equal_var=False)
    t1_name, t1_stat = "Welch two-sample t-test", "t"
else:
    t1 = stats.mannwhitneyu(rain_s, clear_s, alternative="two-sided")
    t1_name, t1_stat = "Mann-Whitney U test", "U"
print(f"[A] Shapiro p clear={sw_clear.pvalue:.3g} rain={sw_rain.pvalue:.3g} -> {t1_name}: "
      f"{t1_stat}={t1.statistic:.2f}, p={t1.pvalue:.3g}")

city_groups = [ti.loc[ti.city == c, "delivery_time_min"] for c in CITIES]
anova = stats.f_oneway(*city_groups)
kw = stats.kruskal(*city_groups)
if both_normal:
    t2, t2_name, t2_stat = anova, "one-way ANOVA", "F"
else:
    t2, t2_name, t2_stat = kw, "Kruskal-Wallis H test", "H"
city_means = ti.groupby("city")["delivery_time_min"].agg(["mean", "median", "count"]).reindex(CITIES)
print(f"[A] city comparison ({t2_name}): {t2_stat}={t2.statistic:.3f}, p={t2.pvalue:.3g} "
      f"(ANOVA F={anova.statistic:.3f}, p={anova.pvalue:.3g})")

obs = pd.crosstab(ti["payment_mode"], ti["cancelled"])
chi = stats.chi2_contingency(obs)
exp = pd.DataFrame(chi.expected_freq, index=obs.index, columns=obs.columns)
rate_by_pay = (obs[1] / obs.sum(axis=1)).rename("cancel_rate")
print(f"[A] chi-square payment_mode x cancelled: chi2={chi.statistic:.2f}, dof={chi.dof}, p={chi.pvalue:.3g}")

dt = ti["delivery_time_min"]
n, xbar, s = len(dt), float(dt.mean()), float(dt.std(ddof=1))
half = 1.96 * s / np.sqrt(n)
ci = (xbar - half, xbar + half)
print(f"[A] 95% CI mean delivery_time_min: {xbar:.3f} +/- {half:.3f} = [{ci[0]:.3f}, {ci[1]:.3f}] (n={n})")

# ------------------------------------------------------------------ write the report
def tbl_obs(df):
    out = df.copy()
    out.columns = [f"cancelled={c}" for c in out.columns]
    return md_table(out, nd=1, index=True)


log_df = pd.DataFrame(log)[["step", "description", "rows", "missing_cells"]]
cw_out = cw.reset_index()
late_out = pd.DataFrame({"city": CITIES, "pct_orders_over_60_min (pandas)": late_pd.to_numpy(),
                         "pct_orders_over_60_min (NumPy)": late_np})
mean_np_df = pd.DataFrame(mean_np, columns=WEATHERS)
mean_np_df.insert(0, "city", CITIES)

rain_med, clear_med = float(rain_s.median()), float(clear_s.median())
rain_mean, clear_mean = float(rain_s.mean()), float(clear_s.mean())
cod_rate = float(rate_by_pay.get("cod", np.nan))
other_rate = float(ti.loc[ti.payment_mode != "cod", "cancelled"].mean())
fastest, slowest = city_means["mean"].idxmin(), city_means["mean"].idxmax()

# Values the own-words paragraphs in ANALYSIS may use as {name}; see reports/analysis/partA.md.
OWN = AnalysisText(ANALYSIS)
V = {
    "skew_delivery_raw": f"{skew_rows[0][1]:.2f}", "skew_delivery_log": f"{skew_rows[0][2]:.2f}",
    "skew_value_raw": f"{skew_rows[1][1]:.2f}", "skew_value_log": f"{skew_rows[1][2]:.2f}",
    "top1": top3.index[0], "top1_r": f"{top3.iloc[0, 0]:.3f}",
    "top2": top3.index[1], "top2_r": f"{top3.iloc[1, 0]:.3f}",
    "top3": top3.index[2], "top3_r": f"{top3.iloc[2, 0]:.3f}",
    "fourth": corr.index[3], "fourth_r": f"{corr.iloc[3, 0]:.3f}",
    "weak_features": ", ".join(corr.index[corr["abs_r"] < 0.05]),
    "clear_median": f"{clear_med:.2f}", "rain_median": f"{rain_med:.2f}",
    "clear_mean": f"{clear_mean:.2f}", "rain_mean": f"{rain_mean:.2f}",
    "rain_median_diff": f"{rain_med - clear_med:.1f}", "rain_mean_diff": f"{rain_mean - clear_mean:.1f}",
    "rain_p": fmt(t1.pvalue),
    "city_mean_min": f"{city_means['mean'].min():.2f}", "city_mean_max": f"{city_means['mean'].max():.2f}",
    "fastest_city": fastest, "slowest_city": slowest, "city_p": fmt(t2.pvalue),
    "cod_rate": f"{cod_rate:.1%}", "other_rate": f"{other_rate:.1%}", "chi2": f"{chi.statistic:.2f}",
    "chi2_p": fmt(chi.pvalue),
    "ci_low": f"{ci[0]:.2f}", "ci_high": f"{ci[1]:.2f}", "mean_delivery": f"{xbar:.2f}", "n_train": f"{n:,}",
}

R = []
R.append("# Part A - Data foundation and statistical audit\n")
R.append("Generated by `PYTHONPATH=. python scripts/partA_clean_and_audit.py`. Every number below is printed "
         "by that script; re-running it reproduces this file exactly (seed 42; the generator uses seed 2026).\n")
R.append("**Training-only rule.** The 80/20 split (seed 42, stratified on `cancelled`) happens straight after "
         "cleaning. The outlier fences, the imputation medians/mode, the skewness values, the correlations and "
         "every hypothesis test are computed on the training set only. The test set is only transformed with "
         "values learned on the training set, then saved.\n")

R.append("## 1. Cleaning log\n")
R.append("Missing cells are counted over `distance_km`, `prep_time_min`, `rider_load` and `weather`. The raw "
         "file is loaded with `keep_default_na=False, na_values=[\"\"]`, so the text `NA` in `weather` is still "
         "text until step 2.\n")
R.append(md_table(log_df))
R.append(f"\nCleaned row count: **{len(clean):,}**. Step 1 removes {log[0]['rows'] - log[1]['rows']} exact "
         f"duplicates. Step 2 raises the missing count by {log[2]['missing_cells'] - log[1]['missing_cells']} "
         f"because the text `NA` becomes a real missing value. Step 3 only changes types, so the counts stay the same. "
         f"Step 4 removes {log[3]['rows'] - log[4]['rows']} impossible rows, and "
         f"{log[3]['missing_cells'] - log[4]['missing_cells']} missing cells leave with them.\n")
R.append("Post-cleaning assertions (all pass): no duplicate rows; `city` has exactly the five values "
         "Bengaluru, Mumbai, Delhi, Hyderabad, Pune; `items` >= 1; `distance_km` > 0 wherever present; every "
         "`order_ts` parsed and within 2026-01-01 00:00 to 2026-04-30 23:59; `order_value_inr` numeric.\n")
R.append("Timestamps are parsed with two explicit format strings (`%Y-%m-%d %H:%M` for year-first and "
         "`%d/%m/%Y %H:%M` for day-first), one for each pattern. `format=\"mixed\"` would silently swap day and "
         "month in the day-first rows whose day is 12 or less.\n")

R.append("## 2. Split, outlier flag and imputation\n")
R.append(md_kv([
    ("train rows", len(train)), ("test rows", len(test)),
    ("cancel rate train", f"{train.cancelled.mean():.4f}"), ("cancel rate test", f"{test.cancelled.mean():.4f}"),
    ("order_value_inr Q1 (train)", fences["q1"]), ("order_value_inr Q3 (train)", fences["q3"]),
    ("IQR (train)", fences["iqr"]), ("lower fence Q1-1.5*IQR", fences["lower"]),
    ("upper fence Q3+1.5*IQR", fences["upper"]),
    ("is_value_outlier = 1 in train", n_out_train), ("is_value_outlier = 1 in test", n_out_test),
], nd=2))
R.append("\nFlagged rows are **kept**, not removed or capped. Part C needs the extreme baskets.\n")
R.append(md_kv([(f"{k} ({'mode' if k == 'weather' else 'median'})", v) for k, v in fill.items()]
               + [("missing cells before imputation (train / test)", f"{miss_tr} / {miss_te}"),
                  ("missing cells after imputation (train / test)",
                   f"{int(train_i.isna().sum().sum())} / {int(test_i.isna().sum().sum())}")],
               nd=2, headers=("imputed column (statistic, learned on train)", "value")))
R.append("\n`data/train.csv` and `data/test.csv` keep their missing values, because the Part B pipelines impute "
         "inside cross-validation. `data/train_imputed.csv` and `data/test_imputed.csv` are the filled copies.\n")

R.append("## 3. Merge and city x weather tables (imputed training set)\n")
R.append(f"`train_imputed` is left-joined to `restaurants.csv` on `restaurant_id` (indicator `_merge_restaurant`) "
         f"and to `customers.csv` on `customer_id` (indicator `_merge_customer`). `customers.city` is dropped "
         f"before the merge, so no duplicate city column is created. Rows: {len(m):,}. `left_only` rows: "
         f"restaurant = {n_left_r}, customer = {n_left_c}.\n")
R.append(md_table(cw_out, nd=4))
R.append("\n**Share of orders with delivery_time_min > 60, by city**\n")
R.append(md_table(late_out, nd=4))
R.append("\n**NumPy 5 x 3 matrix of mean delivery time (rows = city, columns = weather)**. Built from Boolean "
         "masks and axis sums, with no Python loop over rows.\n")
R.append(md_table(mean_np_df, nd=4))
R.append(f"\nMaximum absolute difference between NumPy and pandas: per-city percentage = {diff_late:.2e}, "
         f"5 x 3 mean matrix = {diff_mean:.2e}. Both are below 1e-6, and the script asserts this.\n")

R.append("## 4. Exploratory analysis (training set)\n")
R.append("Skewness is computed on the un-imputed training rows, using the log of the value itself (every value is positive).\n")
R.append(md_table(skew_df, nd=4))
R.append("\n" + OWN.render("skewness",
         f"Both targets are right-skewed. `order_value_inr` is far more skewed "
         f"({skew_rows[1][1]:.2f}) because the injected party-size baskets sit in a long right tail. The log "
         f"transform pulls it to {skew_rows[1][2]:.2f}. `delivery_time_min` goes from {skew_rows[0][1]:.2f} to "
         f"{skew_rows[0][2]:.2f}, so the log mostly removes its mild right skew.", V) + "\n")
R.append("**Correlation of candidate features with delivery_time_min** (Pearson r, pairwise-complete, training "
         "set; weather and payment mode as 0/1 indicators). The three highest |r| are the top three rows.\n")
R.append(md_table(corr.reset_index().rename(columns={"index": "feature"}), nd=4))
R.append("\n" + OWN.render("correlation", f"Top three: **{top3.index[0]}** (r = {top3.iloc[0, 0]:.3f}), **{top3.index[1]}** "
         f"(r = {top3.iloc[1, 0]:.3f}) and **{top3.index[2]}** (r = {top3.iloc[2, 0]:.3f}). Travel distance "
         f"dominates, with kitchen preparation time a clear second. The third is well behind; the next "
         f"feature, {corr.index[3]}, has r = {corr.iloc[3, 0]:.3f}. Features with |r| < 0.05 "
         f"({', '.join(corr.index[corr['abs_r'] < 0.05])}) have essentially no linear relation with "
         f"delivery time.", V) + "\n")
R.append("**Data-quality table** (counts measured on the 12,000 de-duplicated raw rows; the 400 duplicates "
         "themselves are a further accuracy/consistency defect removed by step 1)\n")
R.append(md_table(dq))

R.append("\n## 5. Hypothesis tests (imputed training set, alpha = 0.05)\n")
R.append("### Test 1 - Does rain change delivery time?\n")
R.append(md_kv([
    ("Normality check", "Shapiro-Wilk on 500 random clear-weather and 500 random rain orders (random_state=42)"),
    ("Shapiro-Wilk clear: W, p", f"{sw_clear.statistic:.4f}, {fmt(sw_clear.pvalue)}"),
    ("Shapiro-Wilk rain: W, p", f"{sw_rain.statistic:.4f}, {fmt(sw_rain.pvalue)}"),
    ("Test chosen", t1_name),
    ("Why", "both samples look normal (p > 0.05), so a t-test is valid" if both_normal else
     "at least one sample rejects normality (p < 0.05), so the rank-based Mann-Whitney U test is used "
     "instead of the t-test"),
    ("H0", "delivery time in rain and in clear weather comes from the same distribution (no shift)"
     if not both_normal else "mean delivery time in rain = mean delivery time in clear weather"),
    ("H1", "rain orders' delivery times are shifted relative to clear-weather orders (two-sided)"
     if not both_normal else "the two means differ (two-sided)"),
    ("Sample mean / median (clear)", f"{clear_mean:.2f} / {clear_med:.2f} min"),
    ("Sample mean / median (rain)", f"{rain_mean:.2f} / {rain_med:.2f} min"),
    (f"Test statistic ({t1_stat})", f"{t1.statistic:.2f}"),
    ("p-value", fmt(t1.pvalue)),
    ("Significance level", "0.05"),
    ("Decision", decide(t1.pvalue)),
], headers=("Item", "Result")))
R.append(f"\n**Business reading:** "
         + OWN.render("rain_reading", f"rain orders take longer: the median is {rain_med - clear_med:.1f} minutes higher than in clear "
            f"weather, and the difference is statistically significant. The ETA model needs weather as an "
            f"input, or rainy-day promises will be too optimistic."
            if t1.pvalue < ALPHA else
            "the samples give no evidence that rain changes delivery time, so weather alone does not justify a "
            "different ETA promise.", V) + "\n")

R.append("### Test 2 - Do the five cities differ in delivery time?\n")
R.append(md_table(city_means.reset_index(), nd=3))
R.append("\n" + md_kv([
    ("Test chosen", t2_name),
    ("Why", "test 1's normality check passed, so ANOVA's normality assumption is reasonable" if both_normal else
     "test 1's Shapiro-Wilk check rejected normality, so the rank-based Kruskal-Wallis test is used "
     "instead of ANOVA"),
    ("H0", "delivery time has the same distribution in all five cities"
     if not both_normal else "mean delivery time is equal in all five cities"),
    ("H1", "at least one city's delivery time is shifted" if not both_normal else
     "at least one city's mean differs"),
    (f"Test statistic ({t2_stat})", f"{t2.statistic:.4f}"),
    ("p-value", fmt(t2.pvalue)),
    ("Significance level", "0.05"),
    ("Decision", decide(t2.pvalue)),
    ("Sensitivity: one-way ANOVA F, p", f"{anova.statistic:.4f}, {fmt(anova.pvalue)}"),
], headers=("Item", "Result")))
R.append("\n**Business reading:** "
         + OWN.render("city_reading", f"delivery times differ between cities (slowest on average: {slowest}; fastest: {fastest}). "
            f"City-level staffing or ETA offsets may be justified."
            if t2.pvalue < ALPHA else
            f"there is no evidence that the cities differ in delivery time (city means range only from "
            f"{city_means['mean'].min():.2f} to {city_means['mean'].max():.2f} min). One ETA logic can serve "
            f"all five cities, and city should not be expected to add much to the ETA model.", V) + "\n")

R.append("### Test 3 - Is payment mode associated with cancellation?\n")
R.append("Observed frequencies:\n")
R.append(tbl_obs(obs))
R.append("\nExpected frequencies under independence:\n")
R.append(tbl_obs(exp))
R.append("\nCancellation rate by payment mode:\n")
R.append(md_table(rate_by_pay.reset_index(), nd=4))
R.append("\n" + md_kv([
    ("H0", "payment_mode and cancelled are independent"),
    ("H1", "payment_mode and cancelled are associated"),
    ("Test", "chi-square test of independence"),
    ("Test statistic (chi2)", f"{chi.statistic:.4f}"),
    ("Degrees of freedom", chi.dof),
    ("p-value", fmt(chi.pvalue)),
    ("Significance level", "0.05"),
    ("Decision", decide(chi.pvalue)),
], headers=("Item", "Result")))
R.append("\n**Business reading:** "
         + OWN.render("payment_reading", f"cancellation depends on payment mode. Cash-on-delivery orders cancel at {cod_rate:.1%}, against "
            f"{other_rate:.1%} for all other modes combined, so payment mode is a useful risk signal for Part B."
            if chi.pvalue < ALPHA else
            "there is no evidence that cancellation rates differ by payment mode.", V) + "\n")
R.append("**Association is not causation.** " + OWN.render("causation",
         "This is observational data. Customers who choose cash on delivery may "
         "differ in other ways that also drive cancellation, such as basket size, distance or intent. Removing COD "
         "would not necessarily remove those cancellations; only a controlled experiment could show that.", V) + "\n")

R.append("### Test 4 - 95% confidence interval of mean delivery time\n")
R.append(md_kv([
    ("n", n), ("sample mean x-bar (min)", xbar), ("sample std s (min, ddof=1)", s),
    ("standard error s/sqrt(n)", s / np.sqrt(n)), ("margin 1.96*s/sqrt(n)", half),
    ("95% CI lower", ci[0]), ("95% CI upper", ci[1]),
], headers=("Item", "Value")))
R.append("\n**Interpretation:** " + OWN.render("ci_interpretation", f"if we drew many training sets the same way and built this interval each time, "
         f"about 95% of those intervals would contain the true mean delivery time. Here the interval "
         f"[{ci[0]:.2f}, {ci[1]:.2f}] min is one of them. It is not a 95% probability for this particular "
         f"interval, and it is not a range that holds 95% of individual orders.", V) + "\n")
R.append("**Type I error (test 1):** " + OWN.render("type1_error",
         "concluding that rain changes delivery time when it really does not. The "
         "business would then pad rainy-day ETAs for no reason and look slower than it is.", V) + "\n")
R.append("**Type II error (test 1):** " + OWN.render("type2_error",
         "missing a real rain effect. The business would then keep promising "
         "clear-weather ETAs on rainy days, which leads to late orders, delay credits and unhappy customers.", V) + "\n")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print(f"[A] {OWN.summary()}")
print(f"[A] report written: {REPORT}")
print(f"[A] DONE - cleaned rows {len(clean):,}; train {len(train):,}; test {len(test):,}")
