# Part B, Stage 3 (neural challenger) - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partB_neural.py puts the section below into reports/partB_neural_challenger.md. Edit THIS file.
- Write under "## recommendation", below the comment. At most 150 words (the script checks and stops if longer).
- An empty section keeps the script's default text.
- Type numbers yourself or write {name}; the values are listed in the comment.
- Run:  PYTHONPATH=. python scripts/partB_neural.py   (about 30 seconds)
-->

## recommendation
<!--
Section 5. Which model should be served - the Stage 2 logistic regression or the MLP - and why?
Cover: the PR-AUC and cost of each, whether the bootstrap intervals include zero (is the difference real?),
and the practical side (interpretability, deployment, monitoring).
Values: {n_test} = 2,392, {s2_prauc} = 0.334, {mlp_prauc} = 0.304,
        {prauc_ci_low} = -0.065, {prauc_ci_high} = +0.006,
        {s2_cost} = 5474, {mlp_cost} = 5594 (INR per 1,000 orders), {cost_ci_low} = -307, {cost_ci_high} = +564
-->
