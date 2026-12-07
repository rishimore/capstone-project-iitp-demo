"""Data-drift checks (Part E task 5): two-sample KS test and Population Stability Index.

    PYTHONPATH=. python mlops/drift.py

Reference: data/train.csv. Compared with (a) data/test.csv and (b) a shifted copy of the test set
(distance_km + 4; rows of every other weather value, missing included, relabelled heavy_rain at random,
seed 42, until heavy_rain is exactly 25% of the rows, rounded to the nearest whole row).

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share).
Numeric bins: the edges are the reference quantiles at 0, 0.1, ..., 1 with duplicate edges dropped, so a
feature with few distinct values gets fewer bins (promo_used: one bin, PSI 0 by definition). Values outside
the reference range are counted in the first or last bin. Empty bins get a share of 1e-4.
Weather PSI uses four categories: clear, rain, heavy_rain and missing.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import RAW_INPUT_COLS

SEED = 42
EPS = 1e-4
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
NO_DRIFT, MONITOR = 0.1, 0.2


def flag(psi):
    if psi < NO_DRIFT:
        return "no drift"
    if psi <= MONITOR:
        return "monitor"
    return "significant drift"


def _psi(expected_share, actual_share):
    e = np.where(expected_share == 0, EPS, expected_share)
    a = np.where(actual_share == 0, EPS, actual_share)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, cur, n_bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:                              # every reference value identical
        return 0.0, 1
    lo, hi = edges[0], edges[-1]
    e_cnt, _ = np.histogram(np.clip(ref, lo, hi), bins=edges)
    a_cnt, _ = np.histogram(np.clip(cur, lo, hi), bins=edges)
    return _psi(e_cnt / e_cnt.sum(), a_cnt / a_cnt.sum()), len(edges) - 1


def weather_shares(s):
    s = s.astype(object).where(s.notna(), "missing")
    return s.value_counts().reindex(WEATHER_CATS, fill_value=0)


def psi_weather(ref, cur):
    e, a = weather_shares(ref), weather_shares(cur)
    return _psi((e / e.sum()).to_numpy(), (a / a.sum()).to_numpy()), e, a


def drift_table(ref, cur):
    rows = []
    for c in NUMERIC:
        r, k = ref[c].dropna(), cur[c].dropna()
        psi, bins = psi_numeric(r, k)
        ks = ks_2samp(r, k)
        rows.append({"feature": c, "role": "model feature" if c in RAW_INPUT_COLS else "not a model feature",
                     "bins": bins, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                     "psi": psi, "flag": flag(psi)})
    psi, _, _ = psi_weather(ref["weather"], cur["weather"])
    rows.append({"feature": "weather", "role": "model feature", "bins": len(WEATHER_CATS),
                 "ks_stat": np.nan, "ks_p": np.nan, "psi": psi, "flag": flag(psi)})
    return pd.DataFrame(rows)


def shifted_test(test, seed=SEED, heavy_share=0.25, distance_shift=4.0):
    out = test.copy()
    out["distance_km"] = out["distance_km"] + distance_shift
    target = int(round(heavy_share * len(out)))
    is_heavy = out["weather"].eq("heavy_rain")
    need = target - int(is_heavy.sum())
    rng = np.random.default_rng(seed)
    candidates = out.index[~is_heavy].to_numpy()
    chosen = rng.choice(candidates, size=max(need, 0), replace=False)
    out.loc[chosen, "weather"] = "heavy_rain"
    assert int(out["weather"].eq("heavy_rain").sum()) == target
    return out, need, target


def run():
    train = pd.read_csv("data/train.csv", keep_default_na=True)
    test = pd.read_csv("data/test.csv", keep_default_na=True)
    shifted, relabelled, target = shifted_test(test)
    info = {"train_rows": len(train), "test_rows": len(test),
            "train_weather_missing": int(train["weather"].isna().sum()),
            "test_weather_missing": int(test["weather"].isna().sum()),
            "test_heavy_rain": int(test["weather"].eq("heavy_rain").sum()),
            "relabelled": relabelled, "heavy_rain_after": target}
    return drift_table(train, test), drift_table(train, shifted), info, (train, test, shifted)


if __name__ == "__main__":
    a, b, info, _ = run()
    print(info)
    pd.set_option("display.width", 160)
    print("(a) train vs test\n", a.round(4).to_string(index=False))
    print("(b) train vs shifted test\n", b.round(4).to_string(index=False))
