"""Release gates (Part E task 3). Exit status 0 only if every gate passes.

    PYTHONPATH=. python mlops/pipeline_gates.py                                  # the real training data
    PYTHONPATH=. python mlops/pipeline_gates.py --corrupt-constant rider_load    # deliberate failure demo

Gates
1. data quality on the training file: no missing values after the pipeline's imputation, the exact expected
   number of model features, a binary `cancelled` target, no constant feature, minority-class share at least
   --min-minority-share (default 0.05);
2. model: ETA test RMSE at least 30% below the mean baseline; cancel-risk PR-AUC at least twice the positive
   rate; no NaN in the predicted probabilities;
3. output: cancel-risk labels only 0 or 1; ETA predictions all positive.

The minority-share threshold is a parameter because the right floor depends on the event: for a naturally
rare event the share is a property of the business, not a data fault.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import CANCEL_TARGET, ETA_TARGET, RAW_INPUT_COLS, build_features, compute_freq_counts, make_preprocessor

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"


class Gate:
    def __init__(self, name):
        self.name, self.reasons, self.checks = name, [], []

    def check(self, label, ok, detail):
        self.checks.append((label, ok, detail))
        if not ok:
            self.reasons.append(f"{label}: {detail}")

    @property
    def passed(self):
        return not self.reasons

    def report(self):
        print(f"[{'PASS' if self.passed else 'FAIL'}] {self.name}")
        for label, ok, detail in self.checks:
            print(f"    {'ok  ' if ok else 'FAIL'}  {label}: {detail}")
        return self.passed


def expected_feature_count():
    """Number of columns the saved pipeline's preprocessor produces (the model's input width)."""
    return len(joblib.load(ETA_PATH).named_steps["prep"].get_feature_names_out())


def data_quality_gate(train, min_minority_share=0.05):
    g = Gate("data quality")
    X = build_features(train[RAW_INPUT_COLS], compute_freq_counts(train))
    prep = make_preprocessor(linear=True).fit(X)
    M = prep.transform(X)
    names = prep.get_feature_names_out()
    n_nan = int(np.isnan(M).sum())
    g.check("no missing values after imputation", n_nan == 0, f"{n_nan} missing cells in {M.shape}")
    exp = expected_feature_count()
    g.check("exact expected feature count", M.shape[1] == exp, f"{M.shape[1]} features, expected {exp}")
    y = train[CANCEL_TARGET]
    vals = sorted(pd.unique(y.dropna()).tolist())
    g.check("binary target `cancelled`", vals == [0, 1] and y.notna().all(), f"values {vals}, missing {int(y.isna().sum())}")
    const_raw = [c for c in RAW_INPUT_COLS if train[c].nunique(dropna=True) <= 1]
    const_feat = [n for n, s in zip(names, M.std(axis=0)) if s == 0]
    g.check("no constant feature", not const_raw and not const_feat,
            "none" if not (const_raw or const_feat) else
            f"constant input column(s) {const_raw}; constant model feature(s) {const_feat}")
    share = float(min(y.mean(), 1 - y.mean()))
    g.check(f"minority-class share >= {min_minority_share:.2%}", share >= min_minority_share, f"{share:.4f}")
    return g


def model_gate(train, test):
    g = Gate("model")
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    pred = eta.predict(test[RAW_INPUT_COLS])
    rmse = float(np.sqrt(mean_squared_error(test[ETA_TARGET], pred)))
    base = float(np.sqrt(mean_squared_error(test[ETA_TARGET], np.full(len(test), train[ETA_TARGET].mean()))))
    gain = 1 - rmse / base
    g.check("ETA RMSE >= 30% below baseline", gain >= 0.30,
            f"RMSE {rmse:.3f} vs baseline {base:.3f} ({gain:.1%} lower)")
    p = cancel.predict_proba(test[RAW_INPUT_COLS])[:, 1]
    n_nan = int(np.isnan(p).sum())
    g.check("no NaN in predicted probabilities", n_nan == 0, f"{n_nan} NaN of {len(p)}")
    rate = float(test[CANCEL_TARGET].mean())
    pr_auc = float(average_precision_score(test[CANCEL_TARGET], np.nan_to_num(p)))
    g.check("cancel PR-AUC >= 2 x positive rate", pr_auc >= 2 * rate,
            f"PR-AUC {pr_auc:.4f} vs 2 x {rate:.4f} = {2 * rate:.4f}")
    return g, pred, p


def output_gate(eta_pred, p):
    g = Gate("output")
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        t = json.load(f)["threshold"]
    labels = (p >= t).astype(int)
    vals = sorted(np.unique(labels).tolist())
    g.check("cancel-risk labels only 0 or 1", set(vals) <= {0, 1}, f"labels {vals} at threshold {t}")
    n_bad = int((~(eta_pred > 0)).sum())
    g.check("ETA predictions all positive", n_bad == 0,
            f"{n_bad} non-positive of {len(eta_pred)} (min {np.nanmin(eta_pred):.2f} min)")
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    ap.add_argument("--corrupt-constant", metavar="COLUMN",
                    help="demo: write a copy of the training file with COLUMN set to one constant value to "
                         "logs/ and gate that copy")
    a = ap.parse_args(argv)
    train_path = a.train
    if a.corrupt_constant:
        bad = pd.read_csv(a.train)
        value = bad[a.corrupt_constant].median()
        bad[a.corrupt_constant] = value
        os.makedirs("logs", exist_ok=True)
        train_path = f"logs/train_constant_{a.corrupt_constant}.csv"
        bad.to_csv(train_path, index=False)
        print(f"demo: wrote {train_path} with {a.corrupt_constant} = {value} in every row")
    train, test = pd.read_csv(train_path), pd.read_csv(a.test)
    print(f"gating train={train_path} ({len(train):,} rows), test={a.test} ({len(test):,} rows)")
    dq = data_quality_gate(train, a.min_minority_share)
    mg, eta_pred, p = model_gate(train, test)
    og = output_gate(eta_pred, p)
    results = [g.report() for g in (dq, mg, og)]
    failed = [g for g in (dq, mg, og) if not g.passed]
    if failed:
        print("RELEASE BLOCKED - reasons:")
        for g in failed:
            for r in g.reasons:
                print(f"  - [{g.name}] {r}")
        return 1
    print(f"RELEASE ALLOWED - {len(results)}/3 gates passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
