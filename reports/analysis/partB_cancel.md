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
Accuracy is misleading because only 6.6% of orders are cancelled, so a model that predicts every order as non-cancelled still achieves 93.4% accuracy while failing to identify any cancellations. PR-AUC is a better metric than ROC-AUC because it focuses on the minority cancellation class by measuring precision and recall, helping Zomato understand how many cancellations the model catches and how many flagged orders are actually cancelled.

## leakage
<!--
Section 2. With refund_issued and delivery_time_min the model scores ROC-AUC 0.998. Why is that fake, and
why must both columns be removed?
Values: {leaky_auc} = 0.998
-->
The ROC-AUC of 0.998 is misleading because the model uses data leakage, learning from information that becomes available only after the order outcome is known. Both refund_issued and delivery_time_min must be removed because they are unavailable when an order is placed; if deployed, the model would perform poorly in real-world predictions because it cannot access these future values at prediction time.

## default_threshold
<!--
Section 3. At the default 0.5 threshold the model flags almost nothing. Why? What does class weighting
change?
Values: {positive_rate} = 0.066, {recall_balanced} = 0.73, {precision_balanced} = 0.17
-->
The default 0.5 threshold flags almost no orders because cancellations are rare (6.6%), so most predicted probabilities remain below 0.5, resulting in very low recall. Class weighting gives more importance to cancelled orders, increasing recall to 0.73, but reducing precision to 0.17, meaning Zomato catches more potential cancellations but also generates more false alarms and unnecessary interventions.

## approach_choice
<!--
Section 4. The report already starts with "Chosen by mean CV PR-AUC: (a) LogReg default (0.2596)." Is the
win meaningful given the gap and the fold std? Why do class weights / SMOTE barely change PR-AUC?
Values: {best_cv_prauc} = 0.2596, {runner_up} = (d) RandomForest class_weight=balanced,
        {runner_up_cv_prauc} = 0.2530, {gap} = 0.0067, {fold_std} = 0.0348
-->
Logistic regression is technically the best performer with a CV PR-AUC of 0.2596 compared to 0.2530 for the class-weighted random forest, but the difference is very small relative to fold-to-fold variation, so they are practically tied. Class weighting and SMOTE do not significantly improve PR-AUC because they mainly change the probability distribution or class balance without substantially improving the model's ability to rank high-risk cancellation orders.

## pruning
<!--
Section 5. The unpruned tree vs the pruned tree: what is overfitting here, and what did pruning fix?
Values: {tree_train_prauc} = 1.000, {tree_test_prauc} = 0.085, {pruned_test_prauc} = 0.207,
        {gap_unpruned} = 0.915, {gap_pruned} = -0.004
-->
The unpruned decision tree severely overfits the training data, achieving a perfect PR-AUC of 1.000 but performing poorly on test data with 0.085. Pruning limits the tree's depth and complexity, reducing overfitting and improving generalization; the pruned tree achieves a much better test PR-AUC of 0.207, making it the better-performing model on unseen data.

## threshold_business
<!--
Section 6. Why is 0.10 a better threshold than 0.5 for the business? (A missed cancellation costs INR 120,
an unnecessary call INR 15.)
Values: {threshold} = 0.10, {saving} = 1686.9 (INR per 1,000 orders), {cost_05} = 7161.4, {cost_thr} = 5474.5,
        {recall_05} = 0.10, {recall_thr} = 0.58, {precision_thr} = 0.21
-->
A threshold of 0.10 is better because missing a cancellation costs ₹120, which is eight times more expensive than an unnecessary confirmation call costing ₹15; therefore, catching more potential cancellations is worth the additional false alarms. It reduces the expected cost from ₹7,161.4 to ₹5,474.5 per 1,000 orders, saving ₹1,686.9 per 1,000 orders, which can significantly reduce Zomato's operational losses at scale.

## shap_reading
<!--
Section 7, after the three SHAP orders. How should a reader treat the XGBoost probabilities (it was trained
with scale_pos_weight), and which model is actually served?
-->
The XGBoost risk percentages should be treated as relative risk rankings rather than actual cancellation probabilities because scale_pos_weight inflates the predicted probabilities. They help identify which orders are riskier than others, but the model actually used in production is Logistic Regression with a 0.10 decision threshold, not XGBoost.
