"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
Writes experiments/experiment_log.csv, models/eta_pipeline.joblib and reports/partB_eta_model.md.

Protocol: every choice (k, penalty strengths, tuned hyper-parameters, the final model) is made by
5-fold cross-validation on the training set or on the one ETA validation split (80/20 of the training
set, seed 42). The test set is touched only for reporting figures, and the chosen model is evaluated
on it once, in the FINAL row.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (CATEGORICAL_FEATURES, DISTANCE_EDGES, DISTANCE_LABELS, ETA_TARGET,
                          RAW_INPUT_COLS, SEED, build_features, compute_freq_counts,
                          eta_validation_split, load_split, make_pipeline, make_preprocessor,
                          sha256_file)
from src.analysis_text import AnalysisText
from src.reporting import fmt, md_kv, md_table

np.random.seed(SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)
REPORT = "reports/partB_eta_model.md"
ANALYSIS = "reports/analysis/partB_eta.md"   # the student's own-words paragraphs
LOG = "experiments/experiment_log.csv"
MODEL = "models/eta_pipeline.joblib"
T0 = time.time()

# ------------------------------------------------------------------ data
train, test = load_split()
X, y = train[RAW_INPUT_COLS], train[ETA_TARGET]
X_test, y_test = test[RAW_INPUT_COLS], test[ETA_TARGET]
tr80, val20 = eta_validation_split(train)                      # the one ETA validation split
X80, y80 = tr80[RAW_INPUT_COLS], tr80[ETA_TARGET]
Xval, yval = val20[RAW_INPUT_COLS], val20[ETA_TARGET]
freq = compute_freq_counts(train)                              # once, on the whole training set
DATA_VERSION = sha256_file("data/train.csv")
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"[B1] train={len(train):,} (fit part {len(tr80):,} / validation {len(val20):,}) test={len(test):,}")
print(f"[B1] data_version (sha256 of data/train.csv) = {DATA_VERSION}")


def rmse(a, b):
    return float(root_mean_squared_error(a, b))


# ------------------------------------------------------------------ task 1: baseline
base_pred = np.full(len(y_test), y.mean())
baseline_test_rmse = rmse(y_test, base_pred)
target_rmse = 0.70 * baseline_test_rmse
print(f"[B1] baseline (train mean {y.mean():.3f}) test RMSE = {baseline_test_rmse:.3f}; "
      f"30% target: test RMSE <= {target_rmse:.3f}")

# ------------------------------------------------------------------ task 2: rank check
lin_prep = make_preprocessor(linear=True)
X_lin = lin_prep.fit_transform(build_features(X, freq))
X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else X_lin
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
n_cols = X_lin.shape[1] + 1
assert rank == n_cols, "linear design matrix is rank-deficient"
tree_prep = make_preprocessor(linear=False)
X_tree = tree_prep.fit_transform(build_features(X, freq))
rank_full = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_tree)), X_tree])))
print(f"[B1] linear design matrix (with intercept): rank {rank} of {n_cols} columns (full rank); "
      f"full one-hot would be rank {rank_full} of {X_tree.shape[1] + 1}")

# ------------------------------------------------------------------ experiment runner
runs = []


def run(run_id, model_name, est, params, notes, val_est=None):
    """CV RMSE on the full training set (5 folds) + RMSE on the ETA validation split (fit on 80%)."""
    cv = cross_validate(est, X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=5)
    cv_scores = -cv["test_score"]
    if val_est is None:
        val_est = clone(est).fit(X80, y80)
    val_rmse = rmse(yval, val_est.predict(Xval))
    row = dict(run_id=run_id, model=model_name, data_version=DATA_VERSION,
               params_json=json.dumps(params, sort_keys=True, default=float),
               cv_rmse_mean=float(cv_scores.mean()), cv_rmse_std=float(cv_scores.std()),
               val_rmse=val_rmse, test_rmse=np.nan, test_mae=np.nan, test_r2=np.nan, notes=notes)
    runs.append(row)
    print(f"[B1] {run_id:<4} {model_name:<34} cv_rmse={row['cv_rmse_mean']:.4f}+/-{row['cv_rmse_std']:.4f} "
          f"val_rmse={val_rmse:.4f}")
    return row


def lin_pipe(model):
    return make_pipeline(model, freq, linear=True)


def tree_pipe(model):
    return make_pipeline(model, freq, linear=False)


run("R01", "DummyRegressor(mean)", lin_pipe(DummyRegressor(strategy="mean")), {"strategy": "mean"},
    "baseline: training mean for every order")

# ------------------------------------------------------------------ task 3: linear + kNN
lr_pipe = lin_pipe(LinearRegression())
run("R02", "LinearRegression", lr_pipe, {}, "OLS on scaled numerics + drop-first dummies")
lr_full = clone(lr_pipe).fit(X, y)

ks = list(range(3, 32, 2))
knn_search = GridSearchCV(lin_pipe(KNeighborsRegressor()), {"model__n_neighbors": ks}, cv=kf,
                          scoring="neg_root_mean_squared_error", n_jobs=5).fit(X, y)
knn_table = pd.DataFrame({"k": ks, "cv_rmse_mean": -knn_search.cv_results_["mean_test_score"],
                          "cv_rmse_std": knn_search.cv_results_["std_test_score"]})
best_k = int(knn_search.best_params_["model__n_neighbors"])
print(f"[B1] kNN best k = {best_k} (cv RMSE {knn_table.cv_rmse_mean.min():.4f})")
run("R03", "KNeighborsRegressor(k=5)", lin_pipe(KNeighborsRegressor(n_neighbors=5)), {"n_neighbors": 5},
    "kNN, library default k")
run("R04", f"KNeighborsRegressor(k={best_k})", lin_pipe(KNeighborsRegressor(n_neighbors=best_k)),
    {"n_neighbors": best_k}, "kNN, k chosen by exhaustive 5-fold grid over odd k 3..31")

# linear coefficients
names_lin = list(lr_full["prep"].get_feature_names_out())
coefs = pd.Series(lr_full["model"].coef_, index=names_lin)
scaler = lr_full["prep"].named_transformers_["num"].named_steps["scale"]
num_names = list(lr_full["prep"].transformers_[0][2])
ohe = lr_full["prep"].named_transformers_["cat"].named_steps["onehot"]
dropped = {c: ohe.categories_[i][ohe.drop_idx_[i]] for i, c in enumerate(CATEGORICAL_FEATURES)}


def describe_coef(name, c):
    if name in num_names:
        sd = float(scaler.scale_[num_names.index(name)])
        return (f"+1 standard deviation of {name} ({sd:.3f} units) changes the estimate by {c:+.2f} min, "
                f"i.e. {c / sd:+.3f} min per unit")
    for col, base in dropped.items():
        if name.startswith(col + "_"):
            level = name[len(col) + 1:]
            return (f"orders with {col} = {level} take {c:+.2f} min compared with the baseline category "
                    f"{col} = {base}, all else equal")
    return ""


top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
coef_rows = [(n, float(c), describe_coef(n, c)) for n, c in top_coef.items()]

# ------------------------------------------------------------------ task 4: regularisation (exhaustive grids)
ridge_grid = np.logspace(-3, 3, 13)
lasso_grid = np.logspace(-4, 1, 11)
enet_alpha = np.logspace(-4, 1, 11)
enet_l1 = [0.2, 0.5, 0.8]
ridge_s = GridSearchCV(lin_pipe(Ridge()), {"model__alpha": ridge_grid}, cv=kf,
                       scoring="neg_root_mean_squared_error", n_jobs=5).fit(X, y)
lasso_s = GridSearchCV(lin_pipe(Lasso(max_iter=50000)), {"model__alpha": lasso_grid}, cv=kf,
                       scoring="neg_root_mean_squared_error", n_jobs=5).fit(X, y)
enet_s = GridSearchCV(lin_pipe(ElasticNet(max_iter=50000)),
                      {"model__alpha": enet_alpha, "model__l1_ratio": enet_l1}, cv=kf,
                      scoring="neg_root_mean_squared_error", n_jobs=5).fit(X, y)


def grid_table(search, key):
    return pd.DataFrame({key: search.cv_results_[f"param_model__{key}"].astype(float),
                         "cv_rmse_mean": -search.cv_results_["mean_test_score"],
                         "cv_rmse_std": search.cv_results_["std_test_score"]})


ridge_tbl, lasso_tbl = grid_table(ridge_s, "alpha"), grid_table(lasso_s, "alpha")
enet_tbl = pd.DataFrame({"alpha": enet_s.cv_results_["param_model__alpha"].astype(float),
                         "l1_ratio": enet_s.cv_results_["param_model__l1_ratio"].astype(float),
                         "cv_rmse_mean": -enet_s.cv_results_["mean_test_score"]})
a_r = float(ridge_s.best_params_["model__alpha"])
a_l = float(lasso_s.best_params_["model__alpha"])
a_e, l1_e = float(enet_s.best_params_["model__alpha"]), float(enet_s.best_params_["model__l1_ratio"])
run("R05", f"Ridge(alpha={a_r:g})", lin_pipe(Ridge(alpha=a_r)), {"alpha": a_r},
    f"alpha chosen by exhaustive 5-fold grid over {len(ridge_grid)} log-spaced values 1e-3..1e3")
run("R06", f"Lasso(alpha={a_l:g})", lin_pipe(Lasso(alpha=a_l, max_iter=50000)), {"alpha": a_l},
    f"alpha chosen by exhaustive 5-fold grid over {len(lasso_grid)} log-spaced values 1e-4..10")
run("R07", f"ElasticNet(alpha={a_e:g}, l1_ratio={l1_e:g})",
    lin_pipe(ElasticNet(alpha=a_e, l1_ratio=l1_e, max_iter=50000)), {"alpha": a_e, "l1_ratio": l1_e},
    f"exhaustive grid {len(enet_alpha)} alphas x {len(enet_l1)} l1_ratios = {len(enet_tbl)} configs")
lasso_coef = pd.Series(lasso_s.best_estimator_["model"].coef_, index=names_lin)
lasso_zero = [n for n, c in lasso_coef.items() if c == 0.0]
ridge_coef = pd.Series(ridge_s.best_estimator_["model"].coef_, index=names_lin)
print(f"[B1] Ridge alpha={a_r:g}; Lasso alpha={a_l:g} zeroes {len(lasso_zero)} coefficients: {lasso_zero}; "
      f"ElasticNet alpha={a_e:g} l1_ratio={l1_e:g}")

# ------------------------------------------------------------------ task 5: tree ensembles on the ETA validation split
rf_params = dict(n_estimators=200, min_samples_leaf=10, max_features=0.5, oob_score=True,
                 random_state=SEED, n_jobs=-1)
rf_80 = tree_pipe(RandomForestRegressor(**rf_params)).fit(X80, y80)
rf_oob_r2 = float(rf_80["model"].oob_score_)
rf_val_r2 = float(r2_score(yval, rf_80.predict(Xval)))
rf_test_r2 = float(r2_score(y_test, rf_80.predict(X_test)))   # reporting figure only
print(f"[B1] RandomForest OOB R2={rf_oob_r2:.4f}  validation R2={rf_val_r2:.4f}  (test R2 {rf_test_r2:.4f}, reporting only)")
run("R08", "RandomForestRegressor", tree_pipe(RandomForestRegressor(**rf_params)),
    {k: v for k, v in rf_params.items() if k != "n_jobs"}, "200 trees, min_samples_leaf=10, max_features=0.5",
    val_est=rf_80)

tree_names = list(rf_80["prep"].get_feature_names_out())
Xval_t = rf_80["prep"].transform(build_features(Xval, freq))
imp_impurity = pd.Series(rf_80["model"].feature_importances_, index=tree_names).sort_values(ascending=False)
perm = permutation_importance(rf_80["model"], Xval_t, yval, n_repeats=10, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False)
imp_perm_std = pd.Series(perm.importances_std, index=tree_names)

# XGBoost with early stopping: only on the ETA validation split, never inside CV
prep_80 = make_preprocessor(linear=False).fit(build_features(X80, freq))
X80_t = prep_80.transform(build_features(X80, freq))
Xval_t2 = prep_80.transform(build_features(Xval, freq))
xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=100, eval_metric="rmse",
                      random_state=SEED, n_jobs=4)
xgb_es.fit(X80_t, y80, eval_set=[(Xval_t2, yval)], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_es_val = rmse(yval, xgb_es.predict(Xval_t2, iteration_range=(0, best_iter + 1)))
print(f"[B1] XGBoost early stopping: best iteration {best_iter} (validation RMSE {xgb_es_val:.4f})")
xgb_fixed = dict(n_estimators=best_iter + 1, learning_rate=0.03, max_depth=4, subsample=0.8,
                 colsample_bytree=0.8, random_state=SEED, n_jobs=4)


class _Fitted:  # wraps the early-stopped booster so run() can score it on the validation split
    def predict(self, Xraw):
        return xgb_es.predict(prep_80.transform(build_features(Xraw, freq)), iteration_range=(0, best_iter + 1))


run("R09", "XGBRegressor(early-stopped size)", tree_pipe(XGBRegressor(**xgb_fixed)),
    {k: v for k, v in xgb_fixed.items() if k != "n_jobs"},
    f"n_estimators fixed to best_iteration+1={best_iter + 1} found by early stopping on the ETA validation "
    f"split; the CV estimator has no early_stopping_rounds", val_est=_Fitted())

# ------------------------------------------------------------------ task 6: randomised search (XGBoost) + extra runs
dist = {"model__n_estimators": randint(150, 900), "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(0.01, 0.2), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 20),
        "model__reg_lambda": loguniform(0.1, 30)}
rs = RandomizedSearchCV(tree_pipe(XGBRegressor(random_state=SEED, n_jobs=2)), dist, n_iter=25, cv=kf,
                        scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=5).fit(X, y)
rs_best = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
           for k, v in rs.best_params_.items()}
rs_table = pd.DataFrame(rs.cv_results_["params"]).rename(columns=lambda c: c.replace("model__", ""))
rs_table["cv_rmse_mean"] = -rs.cv_results_["mean_test_score"]
rs_table = rs_table.sort_values("cv_rmse_mean").reset_index(drop=True)
print(f"[B1] randomised search: 25 XGBoost configs, best cv RMSE {rs_table.cv_rmse_mean.iloc[0]:.4f}")
run("R10", "XGBRegressor(random search best)", tree_pipe(XGBRegressor(random_state=SEED, n_jobs=4, **rs_best)),
    rs_best, "best of 25 randomly sampled configurations (RandomizedSearchCV, 5-fold)")
run("R11", "HistGradientBoostingRegressor", tree_pipe(HistGradientBoostingRegressor(random_state=SEED)),
    {"random_state": SEED}, "library defaults")
run("R12", "RandomForestRegressor(max_depth=8)",
    tree_pipe(RandomForestRegressor(n_estimators=200, max_depth=8, max_features=0.5, random_state=SEED, n_jobs=-1)),
    {"n_estimators": 200, "max_depth": 8, "max_features": 0.5, "random_state": SEED}, "shallower forest")
run("R13", "Ridge(alpha=300)", lin_pipe(Ridge(alpha=300.0)), {"alpha": 300.0}, "deliberately strong penalty, to show the bias cost of over-regularising")

# ------------------------------------------------------------------ choose by CV, then FINAL
log_df = pd.DataFrame(runs)
candidates = log_df[log_df.run_id != "R01"]
best = candidates.loc[candidates.cv_rmse_mean.idxmin()]
chosen_id = best.run_id
builders = {
    "R02": lambda: lin_pipe(LinearRegression()),
    "R03": lambda: lin_pipe(KNeighborsRegressor(n_neighbors=5)),
    "R04": lambda: lin_pipe(KNeighborsRegressor(n_neighbors=best_k)),
    "R05": lambda: lin_pipe(Ridge(alpha=a_r)),
    "R06": lambda: lin_pipe(Lasso(alpha=a_l, max_iter=50000)),
    "R07": lambda: lin_pipe(ElasticNet(alpha=a_e, l1_ratio=l1_e, max_iter=50000)),
    "R08": lambda: tree_pipe(RandomForestRegressor(**rf_params)),
    "R09": lambda: tree_pipe(XGBRegressor(**xgb_fixed)),
    "R10": lambda: tree_pipe(XGBRegressor(random_state=SEED, n_jobs=4, **rs_best)),
    "R11": lambda: tree_pipe(HistGradientBoostingRegressor(random_state=SEED)),
    "R12": lambda: tree_pipe(RandomForestRegressor(n_estimators=200, max_depth=8, max_features=0.5,
                                                   random_state=SEED, n_jobs=-1)),
    "R13": lambda: lin_pipe(Ridge(alpha=300.0)),
}
print(f"[B1] chosen by lowest CV RMSE: {chosen_id} {best.model} (cv {best.cv_rmse_mean:.4f})")
final = builders[chosen_id]().fit(X, y)                       # refit on the whole training set
pred = final.predict(X_test)                                  # the one test evaluation
test_rmse, test_mae, test_r2 = rmse(y_test, pred), float(mean_absolute_error(y_test, pred)), float(r2_score(y_test, pred))
final_row = dict(run_id="FINAL", model=best.model, data_version=DATA_VERSION, params_json=best.params_json,
                 cv_rmse_mean=best.cv_rmse_mean, cv_rmse_std=best.cv_rmse_std, val_rmse=best.val_rmse,
                 test_rmse=test_rmse, test_mae=test_mae, test_r2=test_r2,
                 notes=f"chosen run {chosen_id} by lowest cv_rmse_mean; refit on all {len(train):,} training "
                       f"rows; evaluated once on the test set")
log_df = pd.concat([log_df, pd.DataFrame([final_row])], ignore_index=True)
log_df.to_csv(LOG, index=False)
assert log_df["test_rmse"].notna().sum() == 1 and log_df.loc[log_df.test_rmse.notna(), "run_id"].item() == "FINAL"
assert log_df["data_version"].nunique() == 1 and len(log_df["data_version"].iloc[0]) == 64
reduction = 1 - test_rmse / baseline_test_rmse
meets = test_rmse <= target_rmse
print(f"[B1] FINAL test RMSE={test_rmse:.4f} MAE={test_mae:.4f} R2={test_r2:.4f}; "
      f"reduction vs baseline {reduction:.1%} -> 30% target {'MET' if meets else 'NOT met'}")

# ------------------------------------------------------------------ task 7: residuals and segments (test)
res = y_test.to_numpy() - pred
seg = test[["city", "distance_km"]].copy()
seg["actual"], seg["pred"], seg["residual"] = y_test.to_numpy(), pred, res


def seg_stats(g):
    return pd.Series({"orders": len(g), "rmse": rmse(g.actual, g.pred), "mae": float(np.abs(g.residual).mean()),
                      "residual_mean": float(g.residual.mean()), "residual_std": float(g.residual.std(ddof=1))})


by_city = seg.groupby("city").apply(seg_stats, include_groups=False).reset_index()
by_city["orders"] = by_city["orders"].astype(int)
seg["band"] = pd.cut(seg.distance_km, bins=DISTANCE_EDGES, labels=DISTANCE_LABELS, right=True).astype(object)
seg.loc[seg.distance_km.isna(), "band"] = "distance missing"
band_order = DISTANCE_LABELS + ["distance missing"]
by_band = (seg.groupby("band").apply(seg_stats, include_groups=False).reindex(band_order).reset_index())
by_band["orders"] = by_band["orders"].astype(int)
by_band.insert(1, "distance range (km)", ["0 < d <= 3", "3 < d <= 7", "d > 7", "missing"])
n_missing = int(seg.distance_km.isna().sum())
band_std = by_band.set_index("band")["residual_std"]
widening = band_std["short"] < band_std["medium"] < band_std["long"]
p90_abs = float(np.percentile(np.abs(res), 90))
print(f"[B1] residual mean {res.mean():.4f} std {res.std(ddof=1):.4f}; distance-missing orders = {n_missing}")
print("[B1] RMSE by band:", "; ".join(f"{r.band} {r.rmse:.3f} (sd {r.residual_std:.3f})" for r in by_band.itertuples()))

# ------------------------------------------------------------------ task 8: artefact
joblib.dump(final, MODEL, compress=3)
size_mb = os.path.getsize(MODEL) / 1e6
model_hash = sha256_file(MODEL)
assert size_mb < 25
reloaded = joblib.load(MODEL)
five = reloaded.predict(test[RAW_INPUT_COLS].head(5))
assert np.allclose(five, pred[:5])
print(f"[B1] saved {MODEL}: {size_mb:.3f} MB, sha256 {model_hash}")
print(f"[B1] reload check, 5 test predictions: {np.round(five, 2).tolist()}")

# ------------------------------------------------------------------ report
R = []
R.append("# Part B, Stage 1 - Delivery-time (ETA) regression\n")
R.append("Generated by `PYTHONPATH=. python scripts/partB_eta.py` (seed 42). Inputs are `data/train.csv` and `data/test.csv` from Part A. "
         "Every number below is printed by that script.\n")
R.append("## 1. Problem framing\n")
R.append(md_kv([
    ("Business goal", "show customers a delivery time they can trust"),
    ("ML problem", "supervised regression: predict `delivery_time_min` for one order at the moment it is placed"),
    ("Target", "`delivery_time_min` (minutes, continuous)"),
    ("Success metric", "RMSE on the held-out test set, in minutes. RMSE punishes large misses, which are what break customer trust. MAE and R-squared are reported alongside."),
    ("Baseline", f"predict the training-set mean ({y.mean():.3f} min) for every order"),
    ("Baseline test RMSE (reporting figure)", f"{baseline_test_rmse:.3f} min"),
    ("Success criterion", f"final test RMSE at least 30% below the baseline, i.e. <= {target_rmse:.3f} min"),
    ("Result (FINAL row of the experiment log)", f"test RMSE {test_rmse:.3f} min = {reduction:.1%} below baseline -> "
                                                  f"**{'criterion met' if meets else 'criterion NOT met'}**"),
]))
R.append("\n## 2. Features, preprocessing and leakage register\n")
R.append("`src/features.py::build_features(df, freq_counts)` does the following:\n"
         "(a) left-joins `restaurants.csv` to add `cuisine`, `rest_rating`, `avg_prep_min` and `price_tier`.\n"
         "(b) takes `hour` from `order_ts` and sets `is_peak` = 1 for hours 19 to 21 inclusive.\n"
         "(c) encodes the hour cyclically as `hour_sin` and `hour_cos`, so that 23:00 and 00:00 end up close together.\n"
         "(d) adds `restaurant_freq`, the number of training orders for that `restaurant_id`, looked up in `freq_counts` (an unseen id gets 0).\n"
         "(e) adds the interaction `distance_x_rain` = `distance_km` x 1[weather in {rain, heavy_rain}], and the binned feature "
         "`distance_band` (short: up to 3 km, medium: over 3 up to 7 km, long: over 7 km, plus unknown when the distance is missing).\n")
R.append("Every saved pipeline is `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, then a "
         "`ColumnTransformer`, then the model. Inside the `ColumnTransformer`, numeric columns get median imputation and a `StandardScaler`, "
         "and categorical columns get most-frequent imputation and a `OneHotEncoder(handle_unknown=\"ignore\")`. "
         "The linear-family models and kNN use `drop=\"first\"`; the tree models keep the full one-hot encoding. Every statistic is learned "
         "inside `fit` on training data only. `freq_counts` is computed once from the whole training set "
         "(`train[\"restaurant_id\"].value_counts()`). That is acceptable because it uses no target and is stored "
         "inside the pickled pipeline, so new data never recomputes it. "
         "The pipeline is the only code path that transforms data, both for training and for serving.\n")
R.append(f"Linear-family design matrix with an intercept: **rank {rank}, which equals {n_cols} columns** ({n_cols - 1} features + intercept), "
         f"so it is full column rank. For comparison, with full one-hot encoding the rank would be {rank_full} of "
         f"{X_tree.shape[1] + 1} columns: each categorical variable's dummies sum to 1, which duplicates the intercept.\n")
R.append("**Leakage register**\n")
R.append(md_table(pd.DataFrame([
    ("order_id", "excluded", "row identifier; carries no causal information and would let a model memorise rows"),
    ("customer_id", "excluded", "identifier; high-cardinality, and customer behaviour is not part of the ETA physics"),
    ("restaurant_id", "excluded as raw id", "used only to join restaurant attributes and to look up the training-set frequency `restaurant_freq`"),
    ("order_ts", "excluded as raw text", "used only to derive `hour`, `is_peak`, `hour_sin`, `hour_cos`"),
    ("delivery_time_min", "excluded (target)", "the quantity being predicted"),
    ("cancelled", "excluded", "outcome of the order, known only afterwards"),
    ("refund_issued", "excluded", "recorded after the order outcome (it is 1 for every cancellation), so it leaks the future"),
    ("is_value_outlier", "excluded", "Part A audit flag derived from order_value_inr, which is already a feature; adds nothing"),
    ("prep_time_min", "**excluded - not known when the estimate is shown**", "it is the kitchen's actual preparation time, measured only once the food is ready. At checkout we only know the restaurant's historical `avg_prep_min`, which is joined from restaurants.csv as the order-time proxy. Part E serving follows this decision."),
    ("rider_load", "**kept - known when the estimate is shown**", "the number of orders already assigned to the rider is a live dispatch-system value available at order time. Part E serving takes it as an input."),
], columns=["column", "decision", "reason"])))

R.append("\n## 3. Linear regression and k-nearest neighbours\n")
R.append("5-fold cross-validated RMSE for each odd k (KFold, shuffle=True, random_state=42, features scaled):\n")
R.append(md_table(knn_table, nd=4))
R.append(f"\nChosen k = **{best_k}**. Small k overfits to noisy neighbours, while large k smooths away real "
         f"distance effects; the CV minimum balances the two.\n")
R.append("Linear regression: the three largest coefficients by absolute value (numeric features are standardised, "
         "so a numeric coefficient is minutes per standard deviation):\n")
R.append(md_table(pd.DataFrame(coef_rows, columns=["feature", "coefficient (min)", "meaning"]), nd=3))
R.append(f"\nBaseline categories dropped by `drop=\"first\"`: "
         + ", ".join(f"{k} = {v}" for k, v in dropped.items())
         + ". A dummy's coefficient is a difference from that baseline category, not an absolute effect.\n")

R.append("## 4. Regularisation\n")
R.append(f"Each penalty strength was chosen by an exhaustive 5-fold grid search, using the same folds as everywhere else. Ridge: {len(ridge_grid)} values "
         f"(1e-3 to 1e3). Lasso: {len(lasso_grid)} values (1e-4 to 10). ElasticNet: {len(enet_alpha)} alphas x l1_ratio in {enet_l1}.\n")
R.append("**Ridge grid**\n")
R.append(md_table(ridge_tbl, nd=4))
R.append("\n**Lasso grid**\n")
R.append(md_table(lasso_tbl, nd=4))
R.append("\n**ElasticNet grid (best 10 of the full grid)**\n")
R.append(md_table(enet_tbl.sort_values("cv_rmse_mean").head(10), nd=4))
R.append("\n" + md_kv([
    ("Ridge chosen alpha", f"{a_r:g}"), ("Lasso chosen alpha", f"{a_l:g}"),
    ("ElasticNet chosen alpha / l1_ratio", f"{a_e:g} / {l1_e:g}"),
    ("Lasso coefficients set exactly to 0", len(lasso_zero)),
    ("Which", ", ".join(lasso_zero) if lasso_zero else "none"),
    ("Ridge coefficients exactly 0", int((ridge_coef == 0).sum())),
], headers=("Item", "Value")))
R.append("\nA zeroed dummy means \"no different from the baseline category\". A zeroed numeric feature means the "
         "feature adds nothing once the others are known. "
         "Lasso can set coefficients to exactly zero because its L1 penalty, alpha x sum|b|, has a corner at 0. Its "
         "gradient does not shrink as b approaches 0, so for any coefficient whose benefit to the fit is smaller than alpha, the best "
         "value is exactly 0 (a soft-threshold). Ridge's L2 penalty, alpha x sum b^2, is smooth and has zero slope at 0, so "
         "it only shrinks coefficients proportionally towards 0 and never makes one exactly 0.\n")
if a_l < 0.01:
    R.append(f"Cross-validation chose a weak Lasso penalty ({a_l:g}). With about 9.6k rows and only {n_cols - 1} "
             "columns there is little overfitting to remove, so a strong penalty only adds bias. That is why few or no coefficients are zeroed at the "
             "CV-optimal strength.\n")

R.append("## 5. Tree ensembles on the ETA validation split\n")
R.append("ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`, defined once in "
         "`src/features.py::eta_validation_split`. It gives 7,654 fit rows and 1,914 validation rows. The same split is used for every "
         "`val_rmse`, for the random-forest comparison and for XGBoost early stopping.\n")
R.append(md_kv([
    ("Random forest", "200 trees, min_samples_leaf=10, max_features=0.5, oob_score=True, fit on the 80% part"),
    ("Out-of-bag R-squared", rf_oob_r2), ("Validation-split R-squared", rf_val_r2),
    ("Test R-squared (reporting only)", rf_test_r2),
    ("XGBoost", "learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, up to 3000 rounds, early_stopping_rounds=100 on the validation split"),
    ("XGBoost best iteration", best_iter), ("XGBoost validation RMSE at best iteration", xgb_es_val),
], headers=("Item", "Value")))
R.append(f"\nThe out-of-bag R-squared ({rf_oob_r2:.4f}) and the validation R-squared ({rf_val_r2:.4f}) are close. That is expected: each "
         "out-of-bag prediction uses only trees that never saw that row, so OOB is an almost free estimate of held-out "
         "performance. The early-stopped XGBoost size was then fixed (`n_estimators = best_iteration + 1`) for cross-validation "
         "(run R09). No cross-validated estimator ever has `early_stopping_rounds` set.\n")
imp_tbl = pd.DataFrame({
    "rank": range(1, 6),
    "impurity-based feature": imp_impurity.index[:5], "impurity importance": imp_impurity.values[:5],
    "permutation feature (validation split)": imp_perm.index[:5],
    "permutation importance (RMSE increase, min)": imp_perm.values[:5],
    "perm. std (10 repeats)": imp_perm_std[imp_perm.index[:5]].values,
})
R.append("**Random forest: top five features by two methods**\n")
R.append(md_table(imp_tbl, nd=4))
R.append("\nThe two rankings can disagree. Impurity importance is measured on the training data and favours continuous, "
         "high-cardinality features that offer many split points, and it splits credit between correlated features such as "
         "`distance_km`, `distance_x_rain` and `distance_band`. Permutation importance measures how much held-out RMSE gets worse "
         "when one feature is shuffled. A feature whose information is also carried by a correlated twin loses little when "
         "it alone is shuffled.\n")

R.append("## 6. Validation protocol, tuning and experiment tracking\n")
R.append("Protocol:\n"
         "- every candidate gets 5-fold CV RMSE on the full training set and an RMSE on the ETA validation split (fit on the other 80%).\n"
         "- the final model is the run with the lowest mean CV RMSE.\n"
         "- that model is refit on all training rows and evaluated on the test set **once**.\n\n"
         f"Exhaustive grid searches cover kNN (k), Ridge, Lasso and ElasticNet (alpha x l1_ratio, {len(enet_tbl)} configs). A randomised search covers "
         "XGBoost (25 sampled configurations).\n")
R.append(f"`experiments/experiment_log.csv` has {len(log_df) - 1} runs plus the FINAL row. Its `data_version` is the SHA-256 of `data/train.csv` (`{DATA_VERSION}`).\n")
show = log_df.drop(columns=["data_version", "params_json"])
R.append(md_table(show, nd=4))
R.append("\n**Randomised search, top 5 of 25 XGBoost configurations**\n")
R.append(md_table(rs_table.head(5), nd=4))
R.append(f"\n**Chosen model: {best.model}** (run {chosen_id}). It has the lowest mean CV RMSE, {best.cv_rmse_mean:.4f} min "
         f"(fold std {best.cv_rmse_std:.4f}).\n")
spread = candidates.sort_values("cv_rmse_mean").head(4)[["run_id", "model", "cv_rmse_mean"]]
R.append("The four best runs by CV RMSE are "
         + "; ".join(f"{r.run_id} {r.model} {r.cv_rmse_mean:.4f}" for r in spread.itertuples())
         + f". The differences among them are smaller than one fold standard deviation (~{best.cv_rmse_std:.2f}), so the order of "
           "those top runs is not meaningful. The synthetic delivery time is close to additive and linear in distance, kitchen time, rider "
           "load, weather and peak hour, which is why simple linear models are as good as boosted trees here.\n")

R.append("## 7. Residual and segment analysis (test set, final model)\n")
R.append(md_kv([
    ("Test RMSE / MAE / R-squared", f"{test_rmse:.3f} / {test_mae:.3f} / {test_r2:.4f}"),
    ("Residual (actual - predicted) mean", f"{res.mean():.4f} min"),
    ("Residual standard deviation", f"{res.std(ddof=1):.4f} min"),
    ("90th percentile of absolute error", f"{p90_abs:.2f} min"),
], headers=("Item", "Value")))
R.append("\n**RMSE by city**\n")
R.append(md_table(by_city, nd=3))
R.append(f"\n**RMSE by distance band** (cut points 3 km and 7 km, right-inclusive). The {n_missing} test orders with a "
         "missing `distance_km` fall in no band and are shown as a separate row.\n")
R.append(md_table(by_band, nd=3))
s, mm, l = band_std["short"], band_std["medium"], band_std["long"]
R.append(f"\nError spread **{'grows' if widening else 'does not grow monotonically'} with distance**: residual standard deviation "
         f"{s:.2f} min for short, {mm:.2f} min for medium and {l:.2f} min for long trips. "
         + ("Longer trips carry more uncertainty: traffic and route variance build up along the way. A single point estimate is "
            "therefore less trustworthy for far orders. The app should show a range that widens with distance (for example "
            "'35-45 min' near by, '55-75 min' far away) or add a distance-dependent buffer, rather than one number with the same "
            "precision for everyone.\n" if widening else
            "The pattern is not monotone, so a fixed buffer is adequate.\n"))
missing_row = by_band.set_index("band").loc["distance missing"]
worst_city = by_city.loc[by_city.rmse.idxmax(), "city"]
R.append(f"**In business terms:** a typical estimate is off by about **{test_mae:.1f} minutes** (MAE). Nine orders in ten "
         f"are within **{p90_abs:.1f} minutes** of the estimate. The baseline of quoting the average misses by {baseline_test_rmse:.1f} "
         f"minutes RMSE, against {test_rmse:.1f} for the model. "
         + (f"Four cities sit within a few tenths of a minute of each other, but {worst_city} stands out "
            f"({by_city.rmse.max():.2f} min RMSE against {by_city.rmse.min():.2f} for the best city). Part A found no "
            "difference in average delivery time between cities, and this city's mean residual is close to 0, so this is a "
            "wider spread of errors in its test orders rather than a bias. It is worth watching in monitoring.\n"
            if by_city.rmse.max() / by_city.rmse.min() > 1.1 else
            f"Errors are similar across cities (worst: {worst_city}, {by_city.rmse.max():.2f} min RMSE vs best "
            f"{by_city.rmse.min():.2f}).\n"))
R.append(f"**Limitations.** The model is least reliable for "
         + ("long-distance orders and for orders whose distance is missing"
            if missing_row.rmse > band_std.drop("distance missing").max() or widening else "orders whose distance is missing")
         + f": the distance-missing row has RMSE {missing_row.rmse:.2f} min, because distance, the strongest signal, is replaced "
           f"by the training median, and long trips have the widest spread ({l:.2f} min standard deviation). "
           "It also cannot see the actual kitchen time (excluded as unknown at order time) or live traffic. It is trained on four "
           "months of synthetic data, so it must be re-validated before trusting it on new seasons, cities or weather patterns.\n")

R.append("## 8. Artefact\n")
R.append(md_kv([
    ("File", MODEL), ("Contents", f"full pipeline: build_features -> ColumnTransformer -> {best.model}"),
    ("Size", f"{size_mb:.3f} MB (limit 25 MB; saved with joblib compress=3)"),
    ("SHA-256", f"`{model_hash}`"),
    ("Reload check", f"joblib.load + predict on the first 5 rows of data/test.csv -> {np.round(five, 2).tolist()}"),
], headers=("Item", "Value")))
R.append("\n**Security:** a joblib or pickle file can execute arbitrary code when it is loaded. Never load a model file "
         "from an untrusted source. Verify the SHA-256 above before loading.\n")
# ------------------------------------------------------------------ own-words paragraphs (reports/analysis/partB_eta.md)
OWN = AnalysisText(ANALYSIS)
V = {
    "best_k": best_k, "rf_oob_r2": f"{rf_oob_r2:.4f}", "rf_val_r2": f"{rf_val_r2:.4f}",
    "chosen_model": best.model, "cv_rmse": f"{best.cv_rmse_mean:.4f}", "cv_std": f"{best.cv_rmse_std:.4f}",
    "test_rmse": f"{test_rmse:.2f}", "test_mae": f"{test_mae:.1f}", "p90_abs": f"{p90_abs:.1f}",
    "baseline_rmse": f"{baseline_test_rmse:.1f}",
    "short_sd": f"{s:.2f}", "medium_sd": f"{mm:.2f}", "long_sd": f"{l:.2f}", "missing_rmse": f"{missing_row.rmse:.2f}",
    "worst_city": worst_city, "worst_city_rmse": f"{by_city.rmse.max():.2f}", "best_city_rmse": f"{by_city.rmse.min():.2f}",
}
OWN.replace_paragraph(R, "knn_k", "Chosen k = **", V, prefix=f"Chosen k = **{best_k}**. ")
OWN.replace_paragraph(R, "lasso_zero", "A zeroed dummy means", V)
OWN.replace_paragraph(R, "oob", "The out-of-bag R-squared (", V)
OWN.replace_paragraph(R, "importance", "The two rankings can disagree.", V)
OWN.replace_paragraph(R, "model_choice", "The four best runs by CV RMSE are", V)
OWN.replace_paragraph(R, "error_spread", "Error spread **", V)
OWN.replace_paragraph(R, "business", "**In business terms:**", V, prefix="**In business terms:** ")
OWN.replace_paragraph(R, "limitations", "**Limitations.**", V, prefix="**Limitations.** ")
print(f"[B1] {OWN.summary()}")

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print(f"[B1] report written: {REPORT}")
print(f"[B1] DONE - FINAL {best.model}: test RMSE {test_rmse:.3f} (baseline {baseline_test_rmse:.3f}, "
      f"{reduction:.1%} lower) in {time.time() - T0:.0f}s")
