# Part B, Stage 2 (cancellation risk) - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partB_cancel.py puts each section below into reports/partB_cancel_risk.md. Edit THIS file.
- Write under the "## name" heading, below the comment. Do not rename headings.
- An empty section keeps the script's default text. The script prints e.g. "own-words analysis: 3/7 sections".
- Type numbers yourself or write {name}; the values each section can use are listed in its comment.
- Run:  PYTHONPATH=. python scripts/partB_cancel.py   (about 30 seconds)
-->

## metric_choice
<!--
Section 1. Why is accuracy a bad headline metric here, why is ROC-AUC flattering, and why is PR-AUC used?
Values: {dummy_acc} = 93.4% (a model that never flags anything), {positive_rate} = 0.066 (PR-AUC of no skill)
-->

## leakage
<!--
Section 2. With refund_issued and delivery_time_min the model scores ROC-AUC 0.998. Why is that fake, and
why must both columns be removed?
Values: {leaky_auc} = 0.998
-->

## default_threshold
<!--
Section 3. At the default 0.5 threshold the model flags almost nothing. Why? What does class weighting
change?
Values: {positive_rate} = 0.066, {recall_balanced} = 0.73, {precision_balanced} = 0.17
-->

## approach_choice
<!--
Section 4. The report already starts with "Chosen by mean CV PR-AUC: (a) LogReg default (0.2596)." Is the
win meaningful given the gap and the fold std? Why do class weights / SMOTE barely change PR-AUC?
Values: {best_cv_prauc} = 0.2596, {runner_up} = (d) RandomForest class_weight=balanced,
        {runner_up_cv_prauc} = 0.2530, {gap} = 0.0067, {fold_std} = 0.0348
-->

## pruning
<!--
Section 5. The unpruned tree vs the pruned tree: what is overfitting here, and what did pruning fix?
Values: {tree_train_prauc} = 1.000, {tree_test_prauc} = 0.085, {pruned_test_prauc} = 0.207,
        {gap_unpruned} = 0.915, {gap_pruned} = -0.004
-->

## threshold_business
<!--
Section 6. Why is 0.10 a better threshold than 0.5 for the business? (A missed cancellation costs INR 120,
an unnecessary call INR 15.)
Values: {threshold} = 0.10, {saving} = 1686.9 (INR per 1,000 orders), {cost_05} = 7161.4, {cost_thr} = 5474.5,
        {recall_05} = 0.10, {recall_thr} = 0.58, {precision_thr} = 0.21
-->

## shap_reading
<!--
Section 7, after the three SHAP orders. How should a reader treat the XGBoost probabilities (it was trained
with scale_pos_weight), and which model is actually served?
-->
