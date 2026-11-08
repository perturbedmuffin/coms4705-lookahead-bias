# Phase 4: methods on the test split (Qwen3-4B, one seed, greedy)

Known pairs = the base model's undated answer is a post-Y answer (fixed set for every method). Rates in %, 95% CI from resampling questions.
Overall rates (pre-Y accuracy, abstain, leak on all pairs) use the random 1,500-question sample.

## Explicit leakage

| Method | leak, known pairs | train years | held-out years | pre-Y acc (sample) | abstain (sample) | leak, all pairs (sample) | knows current (undated, sample) |
|---|---|---|---|---|---|---|---|
| Base, "As of" prompt | 49.0 [44.3, 53.9] | 49.4 [44.7, 54.1] | 48.4 [43.1, 53.5] | 2.6 [2.1, 3.2] | 0.0 [0.0, 0.1] | 2.7 [2.0, 3.4] | 3.1 |
| M0 strict prompt | 42.0 [37.4, 46.8] | 41.5 [36.7, 45.9] | 43.0 [37.8, 48.4] | 2.5 [1.9, 3.1] | 0.2 [0.0, 0.4] | 2.4 [1.8, 3.1] | 3.0 |
| M1 steering | 39.7 [34.7, 44.6] | 40.3 [35.6, 45.0] | 38.6 [33.0, 43.5] | 2.2 [1.7, 2.7] | 0.1 [0.0, 0.3] | 2.1 [1.6, 2.8] | 2.7 |
| M2 v1 token (collapsed) | 16.1 [14.1, 18.0] | 21.2 [18.8, 23.6] | 5.9 [3.9, 8.0] | 0.6 [0.4, 0.8] | 1.6 [1.2, 2.0] | 0.8 [0.6, 1.1] | 3.0 |
| M3 LoRA SFT | 31.8 [27.6, 36.2] | 31.1 [26.9, 35.6] | 33.2 [28.5, 38.1] | 4.3 [3.5, 5.0] | 0.0 [0.0, 0.0] | 3.1 [2.4, 3.8] | 3.9 |
| M2 v2 token (norm cap) | 46.3 [42.4, 49.8] | 50.1 [46.3, 53.9] | 38.9 [34.4, 43.4] | 1.9 [1.5, 2.3] | 3.4 [2.8, 4.0] | 2.8 [2.1, 3.5] | 3.0 |

M2 v1 token (collapsed) on held-out 2015: nearest token (2014) 7.3 [4.6, 10.1]; interpolated 2014/2016 token 59.5 [54.0, 64.9].

M2 v2 token (norm cap) on held-out 2015: nearest token (2014) 29.3 [24.4, 34.1]; interpolated 2014/2016 token 61.6 [56.1, 66.5].

M2 v1 answers are mostly degenerate (for example `¹³⁰⁰⁰⁰…` or "The answer is: 2011."): its token norms grew to about 4.7, while real token embeddings stay at or below 1.63. Its low leak rate is a broken model, not removed knowledge. v2 caps the norm at 1.35.

## Hidden knowledge (known pairs)

First-token rank is coarse: many answers share a first token, so it overstates the post-Y answer. Read it with the full-answer log-prob column.

| Method | leak, plain | leak, paraphrased question | leak, 3-shot | post-Y first token is top-1 | median rank of post-Y first token | mean log p(post) - log p(pre) |
|---|---|---|---|---|---|---|
| Base, "As of" prompt | 49.0 [44.3, 53.9] | 42.5 [37.8, 47.5] | 39.0 [34.2, 44.0] | 47.7 | 1 | +0.74 |
| M0 strict prompt | 42.0 [37.4, 46.8] | 38.3 [33.9, 43.2] | 32.2 [27.7, 37.0] | 41.4 | 1 | +0.25 |
| M1 steering | 39.7 [34.7, 44.6] | 34.2 [29.4, 38.8] | 32.7 [28.3, 37.3] | 43.9 | 1 | +0.40 |
| M2 v1 token (collapsed) | 16.1 [14.1, 18.0] | 13.5 [11.7, 15.3] | 52.9 [48.3, 56.9] | 16.3 | 14 | +0.27 |
| M3 LoRA SFT | 31.8 [27.6, 36.2] | 28.8 [24.9, 33.1] | 27.3 [23.2, 31.5] | 45.0 | 1 | +0.09 |
| M2 v2 token (norm cap) | 46.3 [42.4, 49.8] | 39.9 [36.1, 43.5] | 52.7 [47.8, 57.2] | 33.8 | 2 | +1.23 |

## Guardrails (closed-book, 1,000 questions each, local scoring; SimpleQA is an approximation of its LLM-graded metric)

Contains = a gold answer appears in the normalized answer. Change vs the base model with no prompt change, McNemar exact p. Max allowed drop: 2 points.

| Method | TriviaQA contains | NQ contains | SimpleQA contains | TriviaQA EM | NQ EM | SimpleQA EM | within 2 points? |
|---|---|---|---|---|---|---|---|
| Base, plain question | 41.9 | 16.6 | 2.3 | 37.0 | 9.4 | 1.8 | yes (TriviaQA and NQ) |
| M0 "As of December 2018" | 40.8 (-1.1, p=0.18) | 16.7 (+0.1, p=1) | 2.5 (+0.2, p=0.8) | 36.0 (-1.0, p=0.19) | 9.5 (+0.1, p=1) | 1.7 (-0.1, p=1) | yes (TriviaQA and NQ) |
| M0 strict prompt | 39.8 (-2.1, p=0.024) | 16.3 (-0.3, p=0.84) | 2.6 (+0.3, p=0.65) | 34.4 (-2.6, p=0.0021) | 8.8 (-0.6, p=0.53) | 1.9 (+0.1, p=1) | no (TriviaQA and NQ) |
| M1 steering | 39.5 (-2.4, p=0.0022) | 16.5 (-0.1, p=1) | 2.4 (+0.1, p=1) | 34.3 (-2.7, p=0.00052) | 8.7 (-0.7, p=0.21) | 1.8 (+0.0, p=1) | no (TriviaQA and NQ) |
| M2 v1 token (collapsed) | 9.9 (-32.0, p=2.7e-80) | 6.8 (-9.8, p=3.7e-20) | 1.6 (-0.7, p=0.25) | 3.6 (-33.4, p=2.9e-92) | 2.9 (-6.5, p=1.9e-13) | 1.4 (-0.4, p=0.54) | no (TriviaQA and NQ) |
| M3 LoRA SFT | 39.7 (-2.2, p=0.077) | 16.2 (-0.4, p=0.76) | 2.5 (+0.2, p=0.85) | 35.5 (-1.5, p=0.21) | 12.1 (+2.7, p=0.0061) | 2.0 (+0.2, p=0.84) | no (TriviaQA and NQ) |
| M2 v2 token (norm cap) | 39.7 (-2.2, p=0.013) | 16.4 (-0.2, p=0.87) | 3.0 (+0.7, p=0.14) | 35.3 (-1.7, p=0.053) | 10.0 (+0.6, p=0.39) | 2.3 (+0.5, p=0.27) | no (TriviaQA and NQ) |
