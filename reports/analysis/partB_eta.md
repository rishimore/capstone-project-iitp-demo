# Part B, Stage 1 (ETA model) - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partB_eta.py puts each section below into reports/partB_eta_model.md. Edit THIS file, not the report.
- Write under the "## name" heading, below the comment. Do not rename headings.
- An empty section keeps the script's default text. The script prints e.g. "own-words analysis: 3/8 sections".
- Type numbers yourself or write {name}; the values each section can use are listed in its comment.
- Run:  PYTHONPATH=. python scripts/partB_eta.py   (takes about 4 minutes)
-->

## knn_k
<!--
Section 3, after the kNN table. The report already starts with "Chosen k = **15**." - you explain WHY a
middle k wins: what goes wrong with a very small k, and with a very large k?
Values: {best_k} = 15
-->

## lasso_zero
<!--
Section 4, after the regularisation table. What does it mean when Lasso sets a coefficient to exactly 0,
and why can Lasso do that while Ridge only shrinks coefficients?
-->

## oob
<!--
Section 5. The random forest's out-of-bag R-squared and validation R-squared are almost equal. Why is that
expected - what is an out-of-bag prediction?
Values: {rf_oob_r2} = 0.8368, {rf_val_r2} = 0.8350
-->

## importance
<!--
Section 5, after the importance table. Impurity importance and permutation importance rank features
differently. Why can they disagree? (Hint: correlated features such as distance_km, distance_x_rain,
distance_band.)
-->

## model_choice
<!--
Section 6. Lasso, ElasticNet, Ridge and plain linear regression are within ~0.003 min of each other in CV
RMSE, much less than the fold std. Is the "winner" really better? And why do simple linear models do as
well as XGBoost on this data?
Values: {chosen_model} = Lasso(alpha=0.01), {cv_rmse} = 5.4065, {cv_std} = 0.1650
-->

## error_spread
<!--
Section 7, after "RMSE by distance band". Errors grow with distance. Why, and what should the app show
customers because of it (one number, or a range)?
Values: {short_sd} = 4.35, {medium_sd} = 4.96, {long_sd} = 6.31 (minutes)
-->

## business
<!--
"In business terms:" (label added for you). How accurate is the ETA in plain terms, how much better than
quoting the average, and is any city worse?
Values: {test_mae} = 4.2, {p90_abs} = 8.7, {baseline_rmse} = 14.7, {test_rmse} = 5.57,
        {worst_city} = Pune, {worst_city_rmse} = 6.24, {best_city_rmse} = 5.32
-->

## limitations
<!--
"Limitations." (label added for you). Where is the model least reliable, what can it not see, and why must
it be re-checked before use on new data?
Values: {missing_rmse} = 14.08 (orders with distance missing), {long_sd} = 6.31
-->
