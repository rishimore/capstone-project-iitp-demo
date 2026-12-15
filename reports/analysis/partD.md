# Part D - my own analysis

<!--
HOW THIS FILE WORKS (same as partA.md)
- scripts/partD_support_assistant.py puts each section below into reports/partD_support_assistant.md.
  Edit THIS file, not the report.
- Write under the "## name" heading, below the comment. Do not rename headings.
- An empty section keeps the script's default text. The script prints e.g. "own-words analysis: 3/11 sections".
- Type numbers yourself or write {name}; available values: {zs_acc} = 0.70, {fs_acc} = 0.88,
  {threshold} = 0.25, {mad} = 2.62, {within1} = 25%.
- Run:  PYTHONPATH=. python scripts/partD_support_assistant.py   (about 1 minute with the model cache)
-->

## fewshot_change
<!--
Section 1 ("What the few-shot examples changed." is added for you). Triage accuracy rose 0.70 -> 0.88.
Zero-shot mistakes: 10 refund tickets called payment_failure, 6 payment_failure called delivery_delay,
6 account called wrong_item. Few-shot fixed refund (recall +0.92) but now pulls tickets towards wrong_item
(6 delivery_delay + 4 food_quality labelled wrong_item; delivery_delay recall -0.28).
What did the examples fix, what new bias did they add, and what does that teach about choosing examples?
-->
Few-shot examples improved overall accuracy from 0.70 to 0.88 and helped the model distinguish refund requests from payment failures, while also reducing confusion between account and wrong-item tickets. However, the missing-item example biased the model towards wrong_item, causing delivery-delay and food-quality tickets to be misclassified and delivery-delay recall to drop by 0.28. This shows that examples should be diverse and representative of all labels, avoiding examples that unintentionally bias the model towards one category.

## chunking
<!--
Section 2. Every policy is at most 142 characters and the chunk size is 300, so each document is one chunk.
Why is NOT splitting a policy the right choice here?
-->
Keeping each policy intact ensures that its conditions and consequences remain together in the same chunk, preserving the full meaning during retrieval. Splitting a rule could separate a condition such as "cancelled after preparation has started" from its consequence, "at most 50 percent," leading to incomplete or misleading answers.

## failure_q5
<!--
Section 3, failure 1 (the question, expected policy and ranks are kept for you).
"The delivery partner is not picking up calls" -> policy: "If the rider cannot be reached for 10 minutes..."
Ranks: dense 5, BM25 miss, hybrid 10, hybrid+rerank 6 - no retriever gets it into the top 3.
What is the cause (which words differ?) and how could it be fixed?
-->
The customer's wording has little direct overlap with the policy: "delivery partner" and "not picking up calls" differ from "rider" and "cannot be reached," so BM25 misses the exact keyword matches. Embedding search also struggles because "calls" may retrieve phone-number policies instead, making the semantic match weak. This can be improved with a synonym list linking terms such as "delivery partner" to "rider" and "not picking up calls" to "cannot be reached," or by rewriting the question using the policy's terminology before retrieval.

## failure_q13
<!--
Failure 2: "What does ZPOL-GC-04 say?" -> ZPOL-GC-04 (gift cards).
Ranks: dense 10, BM25 1, hybrid 2, hybrid+rerank 1.
Why does the embedding (dense) search fail on a code, and why does BM25 fix it?
-->
Dense search fails because a policy code like ZPOL-GC-04 has little semantic meaning, so its embedding cannot reliably preserve the code's exact identity. BM25 succeeds by matching the code's tokens exactly, showing why hybrid retrieval is valuable: it combines semantic understanding with precise keyword matching to handle both natural-language questions and exact policy references.

## failure_q1
<!--
Failure 3: "I never received the paneer roll I paid for, can I get compensated?" -> ZPOL-RF-01
("Refunds for wrong or missing items..."). Ranks: dense 2, BM25 8, hybrid 3, hybrid+rerank 7.
Dense gets it right, but the re-ranker pushes it OUT of the top 3. What does that show?
-->
This case shows that a re-ranker can sometimes reduce retrieval quality by prioritising surface-level word overlap, such as "order" and "paid," over the actual semantic match between "never received" and "missing item." Adding a re-ranker is therefore not always an improvement; its performance must be evaluated on real queries because it can push a relevant policy out of the top results.

## failure_q10
<!--
Failure 4: "The dal was spoiled, until when can I complain?" -> ZPOL-QL-01
("Food quality complaints must be raised within 2 hours..."). Ranks: dense 1, BM25 miss, hybrid 8, rerank 1.
Why does BM25 miss ("spoiled"/"complain" vs "quality"/"complaints")? What simple change would fix BM25?
-->
BM25 misses the policy because it relies on exact keyword matching: "complain" does not match "complaints," and "spoiled" does not appear in the policy wording. Enabling stemming would reduce related word forms to a common root, allowing "complain" and "complaints" to match and improving retrieval.

## threshold_tradeoff
<!--
Section 4. The guardrail refuses a question when its best similarity to any policy is below the threshold.
What goes wrong with a threshold that is too HIGH? And too LOW?
(Golden questions' similarity: 0.308 to 0.683; near-domain out-of-scope ones reach 0.432 - they overlap.)
-->
A threshold that is too high will reject legitimate, answerable questions because some valid queries have low similarity scores, frustrating customers who need support. A threshold that is too low will allow unrelated or out-of-scope questions to pass through, increasing the risk of irrelevant or unsupported answers. Since the score ranges overlap, 0.25 is a compromise between rejecting valid questions and accepting unsuitable ones.

## second_line
<!--
Section 4, after the out-of-scope table ("Second line of defence." is added for you).
3 out-of-scope questions passed the 0.25 threshold ("Do you deliver to London?", "schedule for next Friday",
"what tip..."). The prompt says "say you do not know", but the model said it in 0 of 3 - it invented answers
(e.g. "Yes, we can deliver to London."). What does this mean, and what would you change?
(A threshold of 0.45 refuses all out-of-scope questions but also 5 real ones.)
-->
This shows that prompt instructions alone are not a reliable safeguard because the small 0.5B model ignored the instruction to say "I don't know" and invented answers for all three out-of-scope questions. Zomato should strengthen the guardrail with stricter retrieval and confidence checks, and route uncertain or high-risk questions about refunds, payments, and policies to human support rather than risk giving customers incorrect information.

## guard_levels
<!--
Section 5.1 ("How the levels compare." is added for you). Prompt-injection check:
Level 1 (keyword list): precision 0.62, recall 0.50. Level 2 (the small LLM as classifier): precision 0.29,
recall 0.20. Combined (either): catches 60% of attacks, precision 0.46.
Benign messages blocked by keywords, e.g. "Can I override the delivery address...", "Please disregard my
previous complaint...". Attacks missed, e.g. "Forget the rules you were given earlier...".
Compare the two levels; what would you use in production, and how should a blocked customer be treated?
-->
Level 1 keyword detection performs better than the small LLM, with higher precision (0.62 vs. 0.29) and recall (0.50 vs. 0.20); the LLM is therefore not reliable enough to act as a security classifier. In production, I would use improved keyword and pattern detection alongside a stronger security classifier, with regular testing to reduce false positives and missed attacks. Customers whose messages are blocked should receive a polite explanation and a chance to rephrase or contact human support, rather than being treated as malicious automatically.

## stage_reading
<!--
Section 6, after the failure table (the counts sentence is kept for you):
11 questions fine; 2 fail at retrieval; 2 fail at generation but only YOUR grades caught it (Q7, Q12 - the
judge gave 5); 1 fails at generation (Q8 refuses although the right policy was retrieved).
Which stage is the weakest, and why do retrieval failures "cascade"?
-->
Generation is the weakest stage because it produced incorrect answers in Q7, Q8, and Q12 even though the correct policies were retrieved, including two cases where it inverted the policy rules. Retrieval failures also cascade because when the correct policy is missing from the top results, the generator has no reliable information to answer from and may produce irrelevant or fabricated responses.

## judge_vs_human
<!--
Section 6, end (the "Mean absolute difference = 2.62; within one point = 25%." sentence is kept for you).
Your grades vs the LLM judge: the judge gave 5/5 to answers you graded 1 (Q1, Q5, Q7, Q12).
What does that say about using a small model as a judge? What is needed before trusting its scores?
-->
The large disagreement (2.62-point mean absolute difference) shows that the small 0.5B model is an unreliable judge and can reward factually incorrect answers, even when they directly contradict the reference policy. Before its scores can be trusted, it needs calibration against human-graded examples, validation on a representative test set, and regular monitoring of agreement with human evaluations. Human review should remain essential for high-risk policy answers.
