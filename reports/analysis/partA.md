# Part A - my own analysis

<!--
HOW THIS FILE WORKS
- scripts/partA_clean_and_audit.py reads this file and puts each section below into
  reports/partA_data_audit.md at the right place. Edit THIS file, not the report.
- Write your paragraph under its "## name" heading. Do not rename the headings.
- A section left empty keeps the script's default text, so the report is never broken.
  The script prints how many sections are yours, e.g. "own-words analysis: 3/9 sections".
- You can type numbers yourself, or write {name} and the script fills in the value.
  The values each section can use are listed in its comment (with today's value).
  A misspelt {name} stops the script with an error that lists the valid names.
- Comments like this one never appear in the report.
- After editing:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
-->

## skewness
<!--
Section 4, after the skewness table. Say which column is more skewed, why, and what the log does to each.
Values: {skew_value_raw} = 10.58, {skew_value_log} = 0.67 (order_value_inr)
        {skew_delivery_raw} = 0.72, {skew_delivery_log} = -0.09 (delivery_time_min)
-->
The order_value_inr column is much more positively skewed (10.58) because a small number of very large orders create a long right tail. The log transformation significantly reduced its skewness to 0.67 and also made delivery_time_min more symmetric, reducing its skewness from 0.72 to -0.09.

## correlation
<!--
Section 4, after the correlation table. Name the three strongest features and what they mean for ETA;
mention the features with almost no linear relation.
Values: {top1} {top1_r} = distance_km 0.797, {top2} {top2_r} = prep_time_min 0.376,
        {top3} {top3_r} = weather_heavy_rain 0.239, {fourth} {fourth_r} = rider_load 0.194,
        {weak_features} = order_value_inr, items, promo_used, payment_cod
Tip: start with "Top three: ..." so the reader sees the answer first.
-->
Top three: distance_km (0.797), prep_time_min (0.376), and heavy rain (0.239), which makes real-world sense because longer distances, preparation time, and bad weather increase delivery time. Features like order value, basket size, promo usage, and COD have almost no correlation with delivery time. Therefore, Zomato should prioritize distance, preparation time, and weather when building its ETA prediction model to improve delivery-time accuracy.

## rain_reading
<!--
Test 1 "Business reading:" (the label is added for you). What does the result mean for the business?
Values: {clear_median} = 48.50, {rain_median} = 56.75, {rain_median_diff} = 8.2 (minutes),
        {clear_mean} = 51.50, {rain_mean} = 58.28, {rain_mean_diff} = 6.8, {rain_p} = 3.996e-15
-->
When it rains, the median delivery time increases from 48.5 minutes to 56.75 minutes, meaning deliveries take approximately 8.2 minutes longer. Zomato should adjust its delivery ETA during rainy weather by adding extra buffer time so customers receive realistic delivery estimates and have a better experience.

## city_reading
<!--
Test 2 "Business reading:". Result: fail to reject H0. What does that mean for one ETA logic across cities?
Values: {city_mean_min} = 53.51, {city_mean_max} = 54.17, {fastest_city} = Hyderabad,
        {slowest_city} = Pune, {city_p} = 0.5589
-->
The average delivery times across cities are almost identical, with a difference of less than one minute, and the p-value of 0.56 indicates no statistically significant difference. Therefore, Zomato does not need separate ETA rules for each city and can use a common ETA policy across cities.

## payment_reading
<!--
Test 3 "Business reading:". How strongly is payment mode linked to cancelling, and what is it useful for?
Values: {cod_rate} = 13.6%, {other_rate} = 4.9%, {chi2} = 182.22, {chi2_p} = 2.917e-39
-->
Payment mode is strongly associated with order cancellations, with COD orders having a 13.6% cancellation rate compared to just 4.9% for other payment modes. Zomato can use payment mode as an important feature in its Part B cancellation-risk model to identify high-risk COD orders and take preventive actions, such as confirming orders before processing.

## causation
<!--
Follows the bold "Association is not causation." Explain why the COD result does not prove COD causes
cancellations, and what would be needed to show cause.
-->
No, the higher cancellation rate for COD does not prove that COD itself causes cancellations because COD customers may differ in other ways, such as order size, delivery distance, or purchase intention. Banning COD would not necessarily eliminate cancellations because other factors may also contribute. To establish causation, Zomato could conduct a randomized controlled experiment by randomly assigning eligible customers different payment options and comparing their cancellation rates.

## ci_interpretation
<!--
Test 4 "Interpretation:". Explain what the 95% CI does and does NOT mean.
Values: {ci_low} = 53.62, {ci_high} = 54.21, {mean_delivery} = 53.92, {n_train} = 9,568
-->
The 95% confidence interval [53.62, 54.21] minutes means that if we repeatedly took samples and calculated confidence intervals using the same method, approximately 95% of those intervals would contain the true population mean delivery time. It does not mean that 95% of individual orders fall within this range or that there is a 95% probability that the true mean lies within this specific calculated interval.

## type1_error
<!--
"Type I error (test 1):". What a false alarm about rain would be, and what it would cost the business.
-->
Zomato incorrectly assumes that rain increases delivery time and adds unnecessary buffer time to customer ETAs. This may make estimated delivery times longer than necessary, frustrating customers and potentially reducing orders.

## type2_error
<!--
"Type II error (test 1):". What missing a real rain effect would be, and what it would cost the business.
-->
Zomato fails to recognize that rain actually increases delivery time and does not adjust customer ETAs. Deliveries arrive later than promised, leading to customer dissatisfaction, complaints, and loss of trust.
