# Part C - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partC_customer_intelligence.py puts each section below into reports/partC_customer_intelligence.md.
  Edit THIS file, not the report.
- Write under the "## name" heading, below the comment. Do not rename headings.
- An empty section keeps the script's default text. The script prints e.g. "own-words analysis: 3/9 sections".
- Type numbers yourself or write {name}; the values each section can use are listed in its comment.
- Run:  PYTHONPATH=. python scripts/partC_customer_intelligence.py   (a few seconds)
-->

## k_choice
<!--
Section 1, after the K table. Why K = 3? Use the elbow (how much WCSS drops at each step) and the Dunn index.
Values: {wcss_drop_2_3} = 2686.4 (drop from K=2 to K=3), {wcss_drop_3_4} = 88.9 (K=3 to K=4),
        {dunn_best_k} = 3, {dunn_max} = 0.3342, {k} = 3
-->
K = 3 is the best choice because the WCSS decreases significantly by 2,686 when moving from K = 2 to K = 3, but improves by only 89 when moving to K = 4, indicating diminishing returns. Additionally, K = 3 has the highest Dunn index (0.334), showing the best separation between clusters and making three customer segments the most suitable choice.

## action_late_night
<!--
Section 2, "recommended action" cell for the "Late-night big spenders" segment (338 customers, 18.8%):
5.1 orders a month, highest basket INR 647, 40% of orders late at night, low promo use (15%).
What should Zomato do for them? ONE line: no "|" character and no line breaks (it goes in a table cell).
-->
Ensure reliable late-night service by partnering with more restaurants and maintaining sufficient rider availability to meet their demand.

## action_light_users
<!--
"Occasional light users" (842 customers, 46.8%): 3.1 orders a month, lowest basket INR 281, 10% promo,
5% late night. What should Zomato do for them? ONE line, no "|".
-->
Increase order frequency through personalized recommendations, re-engagement offers, and convenient repeat-order options.

## action_deal_seekers
<!--
"Frequent deal-seekers" (620 customers, 34.4%): 9.0 orders a month, basket INR 421, 45% of orders use a
promo, 10% late night. What should Zomato do for them? ONE line, no "|".
-->
Reduce discount dependency by offering loyalty rewards, subscriptions, and targeted promotions that encourage full-price repeat orders.

## pca_limitation
<!--
Section 2, after the PCA tables ("Limitation of PCA here." is added for you). Why is PCA of limited use on
these four features? (How many components keep 95%? What does a 2-D picture lose? Are the axes easy to explain?)
Values: {n95} = 3 (of 4 components needed for 95% of the variance), {pca_2d_lost} = 6%
-->
PCA is of limited use because three of the four components are needed to retain 95% of the information, so it provides very little dimensionality reduction; a 2-D view also loses 6.1% of the variance. Its axes mix different customer behaviours, making them difficult to interpret and translate into clear marketing actions compared with the original behaviours.

## contamination
<!--
Section 4, after the sensitivity table. Why does contamination 0.005 cap recall and 0.02 cap precision,
while 0.01 works best?
Values: {anomaly_share} = 1.00% (share of orders that are injected anomalies)
Table: 0.005 -> flags 60, recall 0.50; 0.01 -> flags 120, F1 0.975; 0.02 -> flags 240, precision 0.50
-->
At contamination 0.005, the model flags only 60 orders, so it can catch at most half of the 120 true anomalies. At 0.02, it flags 240 orders but catches only 120 true anomalies, meaning half of the flagged orders are false positives and precision falls to 0.50. A contamination of 0.01 works best here because it closely matches the actual 1% anomaly rate, achieving 0.975 precision and recall; in real life, however, the true anomaly rate is unknown, so this setting must be estimated and monitored rather than assumed.

## deployment
<!--
Section 4, "Deployment recommendation (N words)." - AT MOST 120 words (the script checks).
Which anomaly method should be deployed and why? The z-score rule scored a perfect 1.000 - why is that
result fragile? (Skewed data; extreme values inflate the mean and sd and push the cut-off up.)
Values: {if_f1} = 0.975 (isolation forest), {z_f1} = 1.000 (z-score), {skew_all} = 10.46,
        {z_cut} = 9,183 (z cut-off in INR with the anomalies), {z_cut_clean} = 2,056 (without them),
        {min_anom} = 14,264 (smallest injected basket, INR)
-->
Zomato should deploy the isolation forest because it achieves a strong F1 score of 0.975 while using five features to detect anomalies without relying on the mean or standard deviation. The z-score's perfect F1 of 1.000 is fragile because the highly skewed order values violate its normality assumption, and extreme baskets inflate the standard deviation through masking. It worked only because all injected anomalies exceeded ₹14,264; smaller but suspicious baskets, such as ₹8,000, could go undetected. Isolation forest is therefore the safer and more robust choice for production.

## cf_result
<!--
Section 5, after the RMSE table. The item-based recommender beats the global mean. Why, and what limits the
gain? (Think about how empty the ratings matrix is.)
Values: {rmse_cf} = 1.005, {rmse_global} = 1.175, {sparsity} = 91.8%, {ratings_per_user} = 6.6 (of 80
        restaurants), {n_fallback} = 573 (held-out ratings with no similar neighbour, user mean used)
-->
Item-based collaborative filtering outperforms the global mean (RMSE 1.005 vs. 1.175) because it uses each customer's rating history and similarities between restaurants to make more personalized predictions. However, the ratings matrix is 91.8% empty, so sparse data limits the number of useful similarities; for 573 held-out ratings, the model had no similar restaurant to use and had to fall back to the user's average rating.

## cold_start
<!--
Section 5, after the top-5 lists. User 3 gets five predictions of exactly 4.0, ordered just by restaurant id.
Why? What is this problem called, and how could it be handled?
-->
User 3 receives identical predictions because the system has too little rating history to find similar restaurants, so it repeatedly falls back to the user's average rating of 4.0; this is a cold-start problem caused by sparse user data. Zomato can address this by recommending popular or highly rated restaurants, using city- and cuisine-based preferences, and asking new users about their favourite cuisines or restaurant types during onboarding.
