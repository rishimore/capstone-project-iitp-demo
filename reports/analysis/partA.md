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

## correlation
<!--
Section 4, after the correlation table. Name the three strongest features and what they mean for ETA;
mention the features with almost no linear relation.
Values: {top1} {top1_r} = distance_km 0.797, {top2} {top2_r} = prep_time_min 0.376,
        {top3} {top3_r} = weather_heavy_rain 0.239, {fourth} {fourth_r} = rider_load 0.194,
        {weak_features} = order_value_inr, items, promo_used, payment_cod
Tip: start with "Top three: ..." so the reader sees the answer first.
-->

## rain_reading
<!--
Test 1 "Business reading:" (the label is added for you). What does the result mean for the business?
Values: {clear_median} = 48.50, {rain_median} = 56.75, {rain_median_diff} = 8.2 (minutes),
        {clear_mean} = 51.50, {rain_mean} = 58.28, {rain_mean_diff} = 6.8, {rain_p} = 3.996e-15
-->

## city_reading
<!--
Test 2 "Business reading:". Result: fail to reject H0. What does that mean for one ETA logic across cities?
Values: {city_mean_min} = 53.51, {city_mean_max} = 54.17, {fastest_city} = Hyderabad,
        {slowest_city} = Pune, {city_p} = 0.5589
-->

## payment_reading
<!--
Test 3 "Business reading:". How strongly is payment mode linked to cancelling, and what is it useful for?
Values: {cod_rate} = 13.6%, {other_rate} = 4.9%, {chi2} = 182.22, {chi2_p} = 2.917e-39
-->

## causation
<!--
Follows the bold "Association is not causation." Explain why the COD result does not prove COD causes
cancellations, and what would be needed to show cause.
-->

## ci_interpretation
<!--
Test 4 "Interpretation:". Explain what the 95% CI does and does NOT mean.
Values: {ci_low} = 53.62, {ci_high} = 54.21, {mean_delivery} = 53.92, {n_train} = 9,568
-->

## type1_error
<!--
"Type I error (test 1):". What a false alarm about rain would be, and what it would cost the business.
-->

## type2_error
<!--
"Type II error (test 1):". What missing a real rain effect would be, and what it would cost the business.
-->
