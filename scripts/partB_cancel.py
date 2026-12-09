"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Writes models/cancel_pipeline.joblib, models/cancel_threshold.json and reports/partB_cancel_risk.md.

Protocol: the approach is chosen by stratified 5-fold CV on the training set and the threshold by
business cost on training out-of-fold probabilities. The test set only produces reporting figures.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.costs import COST_FN, COST_FP, confusion, cost_per_1000, sweep
from src.features import (CANCEL_TARGET, RAW_INPUT_COLS, SEED, build_features, compute_freq_counts,
                          feature_step, load_split, make_pipeline, make_preprocessor, sha256_file)
from src.analysis_text import AnalysisText
from src.reporting import fmt, md_kv, md_table

np.random.seed(SEED)
REPORT = "reports/partB_cancel_risk.md"
ANALYSIS = "reports/analysis/partB_cancel.md"   # the student's own-words paragraphs
MODEL = "models/cancel_pipeline.joblib"
THRESH = "models/cancel_threshold.json"
LEAKY = ["refund_issued", "delivery_time_min"]
T0 = time.time()

train, test = load_split()
X, y = train[RAW_INPUT_COLS], train[CANCEL_TARGET].astype(int)
X_test, y_test = test[RAW_INPUT_COLS], test[CANCEL_TARGET].astype(int)
freq = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
neg_pos = float((y == 0).sum() / (y == 1).sum())

# ------------------------------------------------------------------ task 9: framing and imbalance
counts = pd.DataFrame({"set": ["train", "test"],
                       "not cancelled (0)": [int((y == 0).sum()), int((y_test == 0).sum())],
                       "cancelled (1)": [int(y.sum()), int(y_test.sum())],
                       "positive rate": [float(y.mean()), float(y_test.mean())]})
dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
dummy_acc = float(accuracy_score(y_test, dummy.predict(X_test)))
noskill_ap = float(y_test.mean())
print(f"[B2] train positives {int(y.sum())}/{len(y)}, test {int(y_test.sum())}/{len(y_test)}; "
      f"'never cancelled' accuracy={dummy_acc:.4f}; no-skill PR-AUC={noskill_ap:.4f}")

# ------------------------------------------------------------------ task 10: leakage demonstration
leaky_X = train[RAW_INPUT_COLS + LEAKY]
leaky = make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True, extra_numeric=LEAKY).fit(leaky_X, y)
leaky_auc = float(roc_auc_score(y_test, leaky.predict_proba(test[RAW_INPUT_COLS + LEAKY])[:, 1]))
leaky_ap = float(average_precision_score(y_test, leaky.predict_proba(test[RAW_INPUT_COLS + LEAKY])[:, 1]))
print(f"[B2] LEAKY logistic regression (with refund_issued, delivery_time_min): test ROC-AUC={leaky_auc:.4f} PR-AUC={leaky_ap:.4f}")


# ------------------------------------------------------------------ task 11: logistic regression at 0.5
def lr_pipe(**kw):
    return make_pipeline(LogisticRegression(max_iter=1000, **kw), freq, linear=True)


def at_threshold(y_true, proba, t=0.5):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    lib = dict(precision=precision_score(y_true, pred, zero_division=0),
               recall=recall_score(y_true, pred, zero_division=0), f1=f1_score(y_true, pred, zero_division=0))
    p_hand = tp / (tp + fp) if (tp + fp) else 0.0
    r_hand = tp / (tp + fn) if (tp + fn) else 0.0
    f_hand = 2 * p_hand * r_hand / (p_hand + r_hand) if (p_hand + r_hand) else 0.0
    assert abs(p_hand - lib["precision"]) < 1e-12 and abs(r_hand - lib["recall"]) < 1e-12 and abs(f_hand - lib["f1"]) < 1e-12
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=float(lib["precision"]),
                recall=float(lib["recall"]), f1=float(lib["f1"]), precision_hand=p_hand, recall_hand=r_hand, f1_hand=f_hand)


lr_def = lr_pipe().fit(X, y)
lr_bal = lr_pipe(class_weight="balanced").fit(X, y)
p_def = lr_def.predict_proba(X_test)[:, 1]
p_bal = lr_bal.predict_proba(X_test)[:, 1]
m_def, m_bal = at_threshold(y_test, p_def), at_threshold(y_test, p_bal)
print(f"[B2] LR default @0.5: TP={m_def['tp']} FP={m_def['fp']} FN={m_def['fn']} TN={m_def['tn']} "
      f"P={m_def['precision']:.4f} R={m_def['recall']:.4f} F1={m_def['f1']:.4f} (hand-computed values match)")
print(f"[B2] LR balanced @0.5: TP={m_bal['tp']} FP={m_bal['fp']} FN={m_bal['fn']} TN={m_bal['tn']} "
      f"P={m_bal['precision']:.4f} R={m_bal['recall']:.4f} F1={m_bal['f1']:.4f} (hand-computed values match)")
five_idx = list(np.argsort(-p_def)[:2]) + list(np.argsort(p_def)[:2]) + [int(np.argsort(p_def)[len(p_def) // 2])]
five = pd.DataFrame({"order_id": test.order_id.iloc[five_idx].astype(str).to_numpy(),
                     "actual": y_test.iloc[five_idx].to_numpy(),
                     "predict() class": lr_def.predict(X_test.iloc[five_idx]),
                     "predict_proba() P(cancel)": p_def[five_idx]})

# ------------------------------------------------------------------ task 12: five approaches, same stratified folds
approaches = {
    "(a) LogReg default": lr_pipe(),
    "(b) LogReg class_weight=balanced": lr_pipe(class_weight="balanced"),
    "(c) LogReg + SMOTE (train folds only)": ImbPipeline([
        ("features", feature_step(freq)), ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=SEED)), ("model", LogisticRegression(max_iter=1000))]),
    "(d) RandomForest class_weight=balanced": make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                               random_state=SEED, n_jobs=1), freq, linear=False),
    "(e) XGBoost scale_pos_weight": make_pipeline(
        XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=neg_pos, eval_metric="logloss", random_state=SEED, n_jobs=1),
        freq, linear=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, est in approaches.items():
    cv = cross_validate(est, X, y, cv=skf, scoring=scoring, n_jobs=5)
    row = {"approach": name}
    for k in scoring:
        row[f"cv {k}"] = float(cv[f"test_{k}"].mean())
    row["pr_auc fold std"] = float(cv["test_pr_auc"].std())
    cmp_rows.append(row)
    print(f"[B2] {name:<42} PR-AUC={row['cv pr_auc']:.4f}+/-{row['pr_auc fold std']:.4f} "
          f"ROC-AUC={row['cv roc_auc']:.4f} P={row['cv precision']:.3f} R={row['cv recall']:.3f} F1={row['cv f1']:.3f}")
cmp_df = pd.DataFrame(cmp_rows).sort_values("cv pr_auc", ascending=False).reset_index(drop=True)
best_name = cmp_df.approach.iloc[0]
gap = float(cmp_df["cv pr_auc"].iloc[0] - cmp_df["cv pr_auc"].iloc[1])
near_tie = gap < float(cmp_df["pr_auc fold std"].iloc[0])
print(f"[B2] best by mean CV PR-AUC: {best_name} (gap to 2nd {gap:.4f}; near-tie={near_tie})")
smote_structure = " -> ".join(f"{n}:{type(s).__name__}" for n, s in approaches["(c) LogReg + SMOTE (train folds only)"].steps)

# ------------------------------------------------------------------ task 13: decision tree and pruning
tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, linear=False).fit(X, y)
tree_pruned = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED),
                            freq, linear=False).fit(X, y)


def ap(est, Xd, yd):
    return float(average_precision_score(yd, est.predict_proba(Xd)[:, 1]))


tree_rows = [("unpruned (no depth limit)", tree_full["model"].get_depth(), tree_full["model"].get_n_leaves(),
              ap(tree_full, X, y), ap(tree_full, X_test, y_test)),
             ("pruned (max_depth=4, min_samples_leaf=50)", tree_pruned["model"].get_depth(),
              tree_pruned["model"].get_n_leaves(), ap(tree_pruned, X, y), ap(tree_pruned, X_test, y_test))]
tree_df = pd.DataFrame(tree_rows, columns=["tree", "depth", "leaves", "train PR-AUC", "test PR-AUC"])
tree_df["train - test gap"] = tree_df["train PR-AUC"] - tree_df["test PR-AUC"]
p1 = float(y.mean())
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(tree_full["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"[B2] tree unpruned train/test PR-AUC {tree_rows[0][3]:.4f}/{tree_rows[0][4]:.4f}; pruned "
      f"{tree_rows[1][3]:.4f}/{tree_rows[1][4]:.4f}; root Gini hand={gini_hand:.10f} library={gini_lib:.10f} (match)")
_sc = tree_pruned["prep"].named_transformers_["num"].named_steps["scale"]
_used = [n for n in ["distance_km", "rider_load", "order_value_inr", "hour_cos"]]
_nums = list(tree_pruned["prep"].transformers_[0][2])
tree_scale = pd.DataFrame({"feature": _used, "training mean": [float(_sc.mean_[_nums.index(n)]) for n in _used],
                           "training std": [float(_sc.scale_[_nums.index(n)]) for n in _used]})
tree_scale["example: z = 1.0 means"] = tree_scale["training mean"] + tree_scale["training std"]
tree_rules = export_text(tree_pruned["model"], feature_names=list(tree_pruned["prep"].get_feature_names_out()),
                         max_depth=4, show_weights=True, decimals=3)

# ------------------------------------------------------------------ task 14: cost-based threshold on training OOF
best_est = approaches[best_name]
oof = cross_val_predict(clone(best_est), X, y, cv=skf, method="predict_proba", n_jobs=5)[:, 1]
thr, sweep_rows = sweep(y, oof)
sweep_df = pd.DataFrame(sweep_rows)
oof_cost_best = float(sweep_df.loc[sweep_df.threshold == thr, "cost_per_1000"].iloc[0])
oof_cost_05 = float(sweep_df.loc[np.isclose(sweep_df.threshold, 0.5), "cost_per_1000"].iloc[0])
final = clone(best_est).fit(X, y)
p_test = final.predict_proba(X_test)[:, 1]


def op_point(t):
    tn, fp, fn, tp = confusion(y_test, p_test, t)
    return dict(threshold=t, tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / (tp + fn) if tp + fn else 0.0,
                precision=tp / (tp + fp) if tp + fp else 0.0, cost_per_1000=cost_per_1000(y_test, p_test, t))


op_best, op_05 = op_point(thr), op_point(0.5)
never_cost = COST_FN * int(y_test.sum()) / len(y_test) * 1000
always_cost = COST_FP * int((y_test == 0).sum()) / len(y_test) * 1000
test_ap, test_auc = float(average_precision_score(y_test, p_test)), float(roc_auc_score(y_test, p_test))
print(f"[B2] cost-optimal threshold on training OOF = {thr:.2f} (OOF cost {oof_cost_best:.1f} INR/1000 vs {oof_cost_05:.1f} at 0.5)")
print(f"[B2] TEST {best_name}: PR-AUC={test_ap:.4f} ROC-AUC={test_auc:.4f}; cost @thr {op_best['cost_per_1000']:.1f} "
      f"INR/1000 (R={op_best['recall']:.3f} P={op_best['precision']:.3f}); @0.5 {op_05['cost_per_1000']:.1f} "
      f"(R={op_05['recall']:.3f} P={op_05['precision']:.3f}); flag-none {never_cost:.1f}; flag-all {always_cost:.1f}")
with open(THRESH, "w") as f:
    json.dump({"threshold": thr, "model": best_name, "chosen_on": "training out-of-fold probabilities (stratified 5-fold, seed 42)",
               "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP, "oof_cost_per_1000_inr": round(oof_cost_best, 4),
               "sweep": "0.05 to 0.95 step 0.01"}, f, indent=1)

# ------------------------------------------------------------------ task 15: SHAP on the XGBoost model
xgb_pipe = clone(approaches["(e) XGBoost scale_pos_weight"]).fit(X, y)
xgb_model = xgb_pipe["model"]
xt_names = list(xgb_pipe["prep"].get_feature_names_out())
Xt_test = xgb_pipe["prep"].transform(build_features(X_test, freq))
explainer = shap.TreeExplainer(xgb_model)
sv = np.asarray(explainer.shap_values(Xt_test))
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xt_test, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=xt_names).sort_values(ascending=False)
p_xgb = xgb_pipe.predict_proba(X_test)[:, 1]
order_idx = {"highest risk": int(np.argmax(p_xgb)),
             "near median": int(np.argsort(p_xgb)[len(p_xgb) // 2]),
             "lowest risk": int(np.argmin(p_xgb))}
feat_test = build_features(X_test, freq)


def describe(feature, raw):
    for col in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
        if feature.startswith(col + "_"):
            level = feature[len(col) + 1:]
            return f"{col.replace('_', ' ')} {'is' if raw[col] == level else 'is not'} {level}"
    v = raw[feature]
    return f"{feature} = {'missing (imputed)' if pd.isna(v) else fmt(float(v), 2)}"


shap_rows, sentences = [], []
for label, i in order_idx.items():
    contrib = pd.Series(sv[i], index=xt_names)
    total = base_value + float(contrib.sum())
    assert abs(total - float(margin[i])) < 1e-4, f"SHAP additivity failed for {label}"
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
    raw = feat_test.iloc[i]
    shap_rows.append({"order": label, "order_id": str(test.order_id.iloc[i]), "P(cancel)": float(p_xgb[i]),
                      "actual": int(y_test.iloc[i]), "base value (log-odds)": base_value,
                      "sum of SHAP": float(contrib.sum()), "base + sum": total, "model margin": float(margin[i]),
                      "abs diff": abs(total - float(margin[i])),
                      "top 3 contributions": "; ".join(f"{n} {c:+.3f}" for n, c in top.items())})
    ups = [describe(n, raw) for n, c in top.items() if c > 0]
    downs = [describe(n, raw) for n, c in top.items() if c < 0]
    s = (f"Order {int(test.order_id.iloc[i])} ({label}, {p_xgb[i]:.1%} risk against a {y.mean():.1%} average): "
         + (f"risk is pushed up because {', '.join(ups)}" if ups else "")
         + ("; " if ups and downs else "")
         + (f"risk is held down because {', '.join(downs)}" if downs else "") + ".")
    sentences.append(s)
print(f"[B2] SHAP additivity holds for 3 orders (max |diff| {max(r['abs diff'] for r in shap_rows):.2e}); "
      f"top-5 global: {', '.join(glob.index[:5])}")

# ------------------------------------------------------------------ task 16: save
joblib.dump(final, MODEL, compress=3)
size_mb = os.path.getsize(MODEL) / 1e6
assert size_mb < 25
assert np.allclose(joblib.load(MODEL).predict_proba(X_test.head(5))[:, 1], p_test[:5])
print(f"[B2] saved {MODEL} ({size_mb:.3f} MB, sha256 {sha256_file(MODEL)}) and {THRESH} (threshold {thr:.2f})")

# ------------------------------------------------------------------ report
R = []
R.append("# Part B, Stage 2 - Cancellation-risk classifier\n")
R.append("Generated by `PYTHONPATH=. python scripts/partB_cancel.py` (seed 42). It uses the Part A split and the Stage 1 "
         "leak-free features (`src/features.py`): `drop=\"first\"` one-hot encoding for logistic regression and full one-hot for the tree models. "
         "Business costs: a missed cancellation (FN) costs INR 120 and an unnecessary confirmation call (FP) costs INR 15.\n")
R.append("## 1. Framing and imbalance\n")
R.append("Positive class: `cancelled = 1`, an order that is cancelled before delivery. The model scores every order "
         "when it is placed, so operations can confirm the risky ones.\n")
R.append(md_table(counts, nd=4))
R.append("\n" + md_kv([("'Never cancelled' dummy accuracy (test)", dummy_acc),
                       ("No-skill PR-AUC (= test positive rate)", noskill_ap)], headers=("Metric", "Value")))
R.append(f"\nAccuracy is a poor headline metric: a model that never flags anything scores {dummy_acc:.1%} and catches zero "
         "cancellations. ROC-AUC is also flattering, because its false-positive rate is divided by the huge number of "
         "negatives, so thousands of needless calls barely move it. The precision-recall AUC is preferred because both of its axes "
         f"are about the rare positive class: how many cancellations we catch and how many of our flags are real. Its no-skill "
         f"value is the {noskill_ap:.3f} positive rate, not 0.5.\n")

R.append("## 2. Leakage audit with evidence\n")
R.append(md_kv([("Plain logistic regression WITH refund_issued and delivery_time_min: test ROC-AUC", leaky_auc),
                ("... test PR-AUC", leaky_ap)], headers=("Leaky model", "Value")))
R.append(f"\nWith those two columns the model looks almost perfect (ROC-AUC {leaky_auc:.3f}), but that is a leak and "
         "it would collapse in production. `refund_issued` is written after the outcome and equals 1 for every cancelled order. "
         "`delivery_time_min` exists only once an order has been delivered (a cancelled order never gets a real one). Neither "
         "is available when the order is placed, so both are removed and every result below uses the leak-free feature set.\n")
R.append("**Leakage register (order time)**. This is the Stage 1 register plus the decisions that are specific to this model.\n")
R.append(md_table(pd.DataFrame([
    ("order_id, customer_id", "excluded", "identifiers"),
    ("restaurant_id, order_ts", "excluded as raw values", "used only through the restaurant join, `restaurant_freq` and hour features"),
    ("cancelled", "excluded (target)", "the label"),
    ("refund_issued", "excluded - **leak**", "recorded after the outcome; 1 for every cancellation (demonstrated above)"),
    ("delivery_time_min", "excluded - **leak**", "only known after delivery; it is the Stage 1 target, not an order-time input"),
    ("is_value_outlier", "excluded", "redundant with order_value_inr"),
    ("prep_time_min", "**excluded - not known at order time**", "actual kitchen time is measured only after cooking; the restaurant's `avg_prep_min` is used instead (same decision as Stage 1)"),
    ("rider_load", "**kept - known at order time**", "live dispatch value at the moment the order is placed (same decision as Stage 1)"),
], columns=["column", "decision", "reason"])))

R.append("\n## 3. Logistic regression at the default 0.5 threshold (test set)\n")
R.append("`LogisticRegression` uses the library defaults (L2, C=1, lbfgs), except `max_iter=1000`, which only gives the solver room to converge.\n")
R.append(md_table(pd.DataFrame([
    {"model": "LogReg default", **{k: m_def[k] for k in ["tp", "fp", "fn", "tn", "precision", "recall", "f1"]}},
    {"model": "LogReg class_weight=balanced", **{k: m_bal[k] for k in ["tp", "fp", "fn", "tn", "precision", "recall", "f1"]}},
]), nd=4))
R.append("\nHand check (precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R), computed from the confusion-matrix "
         "cells and asserted equal to scikit-learn's values within 1e-12):\n")
R.append(md_table(pd.DataFrame([
    {"model": "default", "precision (hand)": m_def["precision_hand"], "precision (sklearn)": m_def["precision"],
     "recall (hand)": m_def["recall_hand"], "recall (sklearn)": m_def["recall"], "F1 (hand)": m_def["f1_hand"], "F1 (sklearn)": m_def["f1"]},
    {"model": "balanced", "precision (hand)": m_bal["precision_hand"], "precision (sklearn)": m_bal["precision"],
     "recall (hand)": m_bal["recall_hand"], "recall (sklearn)": m_bal["recall"], "F1 (hand)": m_bal["f1_hand"], "F1 (sklearn)": m_bal["f1"]},
]), nd=6))
R.append("\n**Class predictions vs probabilities (default model, five test orders)**\n")
R.append(md_table(five, nd=4))
R.append(f"\n`predict()` is just `predict_proba() >= 0.5`. With only {y.mean():.1%} positives, the default model's "
         "probabilities rarely reach 0.5, so it flags almost nothing: high accuracy, low recall. The probabilities still rank risk usefully, "
         "and the cost-based threshold in section 6 exploits that. Class weighting moves the probabilities up, which "
         f"raises recall to {m_bal['recall']:.2f} at the cost of precision ({m_bal['precision']:.2f}).\n")

R.append("## 4. Five approaches, stratified 5-fold CV on the training set\n")
R.append("The same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds are used for all five approaches. Precision, recall and F1 are at the 0.5 threshold.\n")
R.append(md_table(cmp_df, nd=4))
R.append(f"\nSMOTE runs only inside each training fold. Approach (c) is an `imblearn.pipeline.Pipeline` with the structure "
         f"`{smote_structure}`. `cross_validate` refits this whole pipeline on each training fold, so SMOTE "
         "creates synthetic positives from that fold's training rows only. When the pipeline scores the validation fold or the "
         "test set, imblearn skips sampler steps, so those rows are never oversampled.\n")
R.append(f"**Chosen by mean CV PR-AUC: {best_name}** ({cmp_df['cv pr_auc'].iloc[0]:.4f}). "
         + (f"This is a near-tie: the gap to the runner-up, {cmp_df.approach.iloc[1]} ({cmp_df['cv pr_auc'].iloc[1]:.4f}), is "
            f"{gap:.4f}, which is smaller than one fold standard deviation ({cmp_df['pr_auc fold std'].iloc[0]:.4f}). The "
            "data cannot really separate the top approaches. The stated criterion is still applied as written."
            if near_tie else f"The gap to the runner-up is {gap:.4f}, more than one fold standard deviation.")
         + " The class-weighted and SMOTE variants leave the ranking (and so the PR-AUC) almost unchanged, because they mostly "
           "shift probabilities rather than reorder orders. Imbalance is better handled by choosing the threshold (section 6).\n")

R.append("## 5. Interpretable decision tree and pruning\n")
R.append(md_table(tree_df, nd=4))
R.append(f"\nThe unpruned tree memorises the training set (train PR-AUC {tree_rows[0][3]:.3f}) but generalises poorly "
         f"(test {tree_rows[0][4]:.3f}). Pruning reduces the train-test gap from {tree_df['train - test gap'].iloc[0]:.3f} to "
         f"{tree_df['train - test gap'].iloc[1]:.3f}"
         + (" and improves the test PR-AUC." if tree_rows[1][4] > tree_rows[0][4] else ".") + "\n")
R.append(md_kv([("training positive share p", p1), ("hand Gini 1 - (p^2 + (1-p)^2)", f"{gini_hand:.12f}"),
                ("library root impurity tree_.impurity[0]", f"{gini_lib:.12f}"),
                ("absolute difference (asserted < 1e-9)", f"{abs(gini_hand - gini_lib):.2e}")], headers=("Root node", "Value")))
R.append("\n**Pruned tree rules (depth <= 4; weights are [not cancelled, cancelled] training counts)**\n")
R.append("```\n" + tree_rules + "```\n")
R.append("Numeric split values are in standardised units (z-scores), because the tree sits after the StandardScaler. "
         "Raw value = z x std + mean, using these training statistics:\n")
R.append(md_table(tree_scale, nd=3))

R.append("## 6. Threshold chosen by business cost\n")
R.append(f"Expected cost = (120 x FN + 15 x FP) / orders x 1,000, in INR per 1,000 orders. Thresholds 0.05 to 0.95 in "
         f"steps of 0.01 were swept on the **training out-of-fold probabilities** of the chosen model ({best_name}). Those "
         f"probabilities come from the same stratified 5 folds. The test set played no part in the choice.\n")
R.append(f"Chosen threshold: **{thr:.2f}**. Training OOF cost at it is {oof_cost_best:.1f} INR per 1,000 orders, against "
         f"{oof_cost_05:.1f} at 0.5. In theory, a calibrated model should flag whenever P(cancel) x 120 > (1 - P) x 15, i.e. "
         f"P > 15/135 = {15 / 135:.3f}. The empirical choice should land close to that value if the probabilities are well calibrated.\n")
R.append("**Selected rows of the OOF sweep**\n")
sel = sweep_df[sweep_df.threshold.isin(sorted({0.05, 0.08, 0.1, 0.11, 0.12, 0.15, 0.2, 0.3, 0.5, 0.7, 0.95, thr}))].copy()
sel["threshold"] = sel["threshold"].map(lambda t: f"{t:.2f}")
R.append(md_table(sel, nd=1))
R.append("\n**Test set (reporting) at the fixed threshold and at 0.5**\n")
ops = pd.DataFrame([op_best, op_05])
ops["threshold"] = ops["threshold"].map(lambda t: f"{t:.2f}")
R.append(md_table(ops, nd=4))
R.append("\n" + md_kv([("Test PR-AUC / ROC-AUC of the chosen model", f"{test_ap:.4f} / {test_auc:.4f}"),
                       ("Cost if no order is flagged (INR/1000)", never_cost),
                       ("Cost if every order is flagged (INR/1000)", always_cost),
                       (f"Cost at threshold {thr:.2f} (INR/1000)", op_best["cost_per_1000"]),
                       ("Cost at threshold 0.50 (INR/1000)", op_05["cost_per_1000"])], nd=1, headers=("Policy", "Value")))
R.append(f"\nMoving from 0.5 to {thr:.2f} saves {op_05['cost_per_1000'] - op_best['cost_per_1000']:.1f} INR per 1,000 orders on "
         f"the test set. Because a missed cancellation costs eight times as much as a call, the model should call generously: recall "
         f"rises from {op_05['recall']:.2f} to {op_best['recall']:.2f}, and the extra calls are cheap. The threshold is saved in "
         f"`{THRESH}`.\n")

R.append("## 7. Explanation with SHAP (XGBoost, tree explainer)\n")
R.append("`shap.TreeExplainer` on the XGBoost approach (e), refit on the whole training set. SHAP values are in log-odds "
         "units and add up to the model's raw margin, `predict(X, output_margin=True)`.\n")
R.append("**Global importance: top five by mean |SHAP| on the test set**\n")
R.append(md_table(pd.DataFrame({"feature": glob.index[:5], "mean |SHAP| (log-odds)": glob.values[:5]}), nd=4))
R.append("\n**Three test orders**. Additivity is asserted: |base + sum(SHAP) - margin| < 1e-4.\n")
R.append(md_table(pd.DataFrame(shap_rows), nd=4))
R.append("\nThis XGBoost model is trained with `scale_pos_weight`, which up-weights cancellations, so its probabilities are inflated "
         "relative to the true 6.5% rate. Read them as a risk ranking, not as calibrated chances. The served model is the "
         "logistic regression with the cost-chosen threshold.\n")
R.append("\n**In plain language (for an operations manager)**\n")
R.append("\n".join(f"- {s}" for s in sentences) + "\n")

R.append("## 8. Saved artefacts\n")
R.append(md_kv([("Pipeline", f"{MODEL} - build_features -> ColumnTransformer -> {best_name} ({size_mb:.3f} MB)"),
                ("SHA-256", f"`{sha256_file(MODEL)}`"), ("Threshold", f"{THRESH} -> {thr:.2f}")], headers=("Item", "Value")))
R.append("\nModel files execute code when loaded: never load one from an untrusted source.\n")
# ------------------------------------------------------------------ own-words paragraphs (reports/analysis/partB_cancel.md)
OWN = AnalysisText(ANALYSIS)
V = {
    "dummy_acc": f"{dummy_acc:.1%}", "positive_rate": f"{noskill_ap:.3f}", "leaky_auc": f"{leaky_auc:.3f}",
    "recall_balanced": f"{m_bal['recall']:.2f}", "precision_balanced": f"{m_bal['precision']:.2f}",
    "best_approach": best_name, "best_cv_prauc": f"{cmp_df['cv pr_auc'].iloc[0]:.4f}",
    "runner_up": cmp_df.approach.iloc[1], "runner_up_cv_prauc": f"{cmp_df['cv pr_auc'].iloc[1]:.4f}",
    "gap": f"{gap:.4f}", "fold_std": f"{cmp_df['pr_auc fold std'].iloc[0]:.4f}",
    "tree_train_prauc": f"{tree_rows[0][3]:.3f}", "tree_test_prauc": f"{tree_rows[0][4]:.3f}",
    "pruned_test_prauc": f"{tree_rows[1][4]:.3f}",
    "gap_unpruned": f"{tree_df['train - test gap'].iloc[0]:.3f}", "gap_pruned": f"{tree_df['train - test gap'].iloc[1]:.3f}",
    "threshold": f"{thr:.2f}", "saving": f"{op_05['cost_per_1000'] - op_best['cost_per_1000']:.1f}",
    "cost_thr": f"{op_best['cost_per_1000']:.1f}", "cost_05": f"{op_05['cost_per_1000']:.1f}",
    "recall_05": f"{op_05['recall']:.2f}", "recall_thr": f"{op_best['recall']:.2f}",
    "precision_thr": f"{op_best['precision']:.2f}",
}
OWN.replace_paragraph(R, "metric_choice", "Accuracy is a poor headline metric", V)
OWN.replace_paragraph(R, "leakage", "With those two columns the model looks almost perfect", V)
OWN.replace_paragraph(R, "default_threshold", "`predict()` is just", V)
OWN.replace_paragraph(R, "approach_choice", "**Chosen by mean CV PR-AUC:", V,
                      prefix=f"**Chosen by mean CV PR-AUC: {best_name}** ({cmp_df['cv pr_auc'].iloc[0]:.4f}). ")
OWN.replace_paragraph(R, "pruning", "The unpruned tree memorises", V)
OWN.replace_paragraph(R, "threshold_business", "Moving from 0.5 to", V)
OWN.replace_paragraph(R, "shap_reading", "This XGBoost model is trained with `scale_pos_weight`", V)
print(f"[B2] {OWN.summary()}")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print(f"[B2] report written: {REPORT}")
print(f"[B2] DONE - {best_name}: CV PR-AUC {cmp_df['cv pr_auc'].iloc[0]:.4f}, threshold {thr:.2f}, test cost "
      f"{op_best['cost_per_1000']:.1f} INR/1000 (vs {op_05['cost_per_1000']:.1f} at 0.5) in {time.time() - T0:.0f}s")
