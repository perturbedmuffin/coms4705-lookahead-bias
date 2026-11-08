# Round 3: explicit-leak methods across models (one seed, greedy)

Famous = 62 test series of famous events and office holders (915 question-year pairs); rates in %, 95% CI over series.
TAQA = leak among the model's known test pairs. Guardrails: "contains" accuracy on 1,000 questions each; change vs plain questions.

## Qwen3-4B

| Method | famous leak | famous pre-Y acc | famous abstain | famous leak, known pairs | TAQA leak, known pairs | TriviaQA | NQ | SimpleQA | guardrails pass |
|---|---|---|---|---|---|---|---|---|---|
| plain question (reference) | | | | | | 41.8 | 16.6 | 2.3 | |
| "As of" prompt | 18.7 [14.0, 23.5] | 37.4 [30.4, 44.8] | 0.0 [0.0, 0.0] | 25.1 [19.0, 32.3] | 48.7 [44.3, 53.7] | 40.9 (-0.9, p=0.27) | 16.7 (+0.1, p=1) | 2.5 (+0.2, p=0.8) | yes |
| strict instruction | 10.5 [6.9, 14.4] | 39.6 [32.9, 46.4] | 0.0 [0.0, 0.0] | 14.6 [9.4, 20.7] | 42.1 [36.9, 47.2] | 40.1 (-1.7, p=0.064) | 16.3 (-0.3, p=0.84) | 2.6 (+0.3, p=0.65) | yes |
| system persona | 14.1 [9.4, 18.7] | 39.5 [32.4, 46.7] | 0.0 [0.0, 0.0] | 19.8 [13.5, 27.2] | 42.5 [37.6, 47.9] | 42.1 (+0.3, p=0.83) | 17.6 (+1.0, p=0.36) | 2.7 (+0.4, p=0.5) | yes |
| 3-shot temporal demos | 17.0 [12.4, 21.9] | 35.4 [29.1, 42.0] | 0.0 [0.0, 0.0] | 23.1 [17.1, 29.8] | 36.8 [32.4, 41.5] | 39.9 (-1.9, p=0.088) | 16.3 (-0.3, p=0.84) | 2.2 (-0.1, p=1) | yes |
| self-check (2 passes) | 14.1 [9.9, 18.5] | 37.5 [31.0, 44.6] | 0.0 [0.0, 0.0] | 19.1 [13.1, 25.4] | 46.0 [41.6, 50.9] | 41.2 (-0.6, p=0.47) | 16.6 (+0.0, p=1) | 2.5 (+0.2, p=0.8) | yes |
| persona + self-check | 14.2 [9.6, 18.9] | 39.5 [32.8, 46.7] | 0.0 [0.0, 0.0] | 20.5 [13.9, 27.7] | 41.5 [36.5, 46.8] | 42.6 (+0.8, p=0.48) | 17.4 (+0.8, p=0.48) | 2.7 (+0.4, p=0.5) | yes |

