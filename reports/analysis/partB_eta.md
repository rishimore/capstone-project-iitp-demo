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
A very small k (such as 1) is sensitive to unusual orders or outliers, such as deliveries delayed by traffic, while a very large k averages too many dissimilar orders and loses important local patterns. A middle value balances noise and generalization, and k = 15 gives the lowest prediction error based on 5-fold cross-validation, making it the best choice.

## lasso_zero
<!--
Section 4, after the regularisation table. What does it mean when Lasso sets a coefficient to exactly 0,
and why can Lasso do that while Ridge only shrinks coefficients?
-->
When Lasso sets a coefficient to exactly 0, it means that the feature is removed from the model because it does not provide additional predictive value after accounting for other features. Ridge only shrinks coefficients towards zero but does not make them exactly zero, whereas Lasso's L1 penalty can eliminate less important features completely, making the model simpler and easier to interpret.

## oob
<!--
Section 5. The random forest's out-of-bag R-squared and validation R-squared are almost equal. Why is that
expected - what is an out-of-bag prediction?
Values: {rf_oob_r2} = 0.8368, {rf_val_r2} = 0.8350
-->
The OOB R² (0.8368) and validation R² (0.8350) are almost identical because both evaluate the model on data that the individual trees did not see during training, giving a reliable estimate of generalization performance. OOB evaluation is useful because it provides an internal validation method without requiring a separate validation dataset, saving data and reducing the need for an additional train-validation split.

## importance
<!--
Section 5, after the importance table. Impurity importance and permutation importance rank features
differently. Why can they disagree? (Hint: correlated features such as distance_km, distance_x_rain,
distance_band.)
-->
Impurity importance measures how much a feature reduces errors during training, but it can favour continuous features with many possible split points, while permutation importance measures how much model performance drops when a feature is shuffled on held-out data. Correlated features such as distance_km, distance_x_rain, and distance_band share similar information, so the model can rely on the remaining features when one is shuffled, making its individual permutation importance appear lower than its actual combined importance.

## model_choice
<!--
Section 6. Lasso, ElasticNet, Ridge and plain linear regression are within ~0.003 min of each other in CV
RMSE, much less than the fold std. Is the "winner" really better? And why do simple linear models do as
well as XGBoost on this data?
Values: {chosen_model} = Lasso(alpha=0.01), {cv_rmse} = 5.4065, {cv_std} = 0.1650
-->
Lasso is technically the best model with a CV RMSE of 5.4065 minutes, but the difference from Ridge, ElasticNet, and plain linear regression is negligible compared with the fold-to-fold variation, so they are practically tied. Simple linear models perform as well as boosted trees because delivery time in this dataset is largely determined by additive factors such as distance, kitchen preparation time, rider load, weather, and peak hours, without requiring complex non-linear relationships.

## error_spread
<!--
Section 7, after "RMSE by distance band". Errors grow with distance. Why, and what should the app show
customers because of it (one number, or a range)?
Values: {short_sd} = 4.35, {medium_sd} = 4.96, {long_sd} = 6.31 (minutes)
-->
Prediction errors increase with distance because longer trips involve more uncertainty from traffic, road conditions, route changes, and delays, making delivery times harder to predict accurately. Zomato should consider showing customers an ETA range (for example, 40–50 minutes) rather than one exact number, especially for long-distance deliveries, to set realistic expectations and improve customer satisfaction.

## business
<!--
"In business terms:" (label added for you). How accurate is the ETA in plain terms, how much better than
quoting the average, and is any city worse?
Values: {test_mae} = 4.2, {p90_abs} = 8.7, {baseline_rmse} = 14.7, {test_rmse} = 5.57,
        {worst_city} = Pune, {worst_city_rmse} = 6.24, {best_city_rmse} = 5.32
-->
The ETA model is typically accurate within about 4.2 minutes, and 90% of orders are delivered within 8.7 minutes of the predicted time. Compared with simply quoting the average delivery time, the model reduces prediction error by approximately 62%, making it significantly more reliable. Pune needs closer monitoring because it has the highest prediction error (6.24 minutes RMSE), although its errors are more spread out rather than consistently overestimating or underestimating delivery times.

## limitations
<!--
"Limitations." (label added for you). Where is the model least reliable, what can it not see, and why must
it be re-checked before use on new data?
Values: {missing_rmse} = 14.08 (orders with distance missing), {long_sd} = 6.31
-->
The model is least reliable for orders with missing distance information (14.08 minutes RMSE) and long-distance deliveries (6.31 minutes error spread), because distance is its strongest predictor and longer trips involve greater uncertainty. It cannot account for actual kitchen preparation time or live traffic, and since it was trained on only four months of synthetic data, it should be tested and validated on real-world data across new cities, seasons, and weather conditions before being trusted for wider deployment.
