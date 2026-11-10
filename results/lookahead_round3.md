# Explicit-leak methods across models (greedy decoding, thinking off; trained methods: up to 3 training seeds)

Famous = 62 test series of famous events and office holders (915 question-year pairs; 94 in the held-out years 2015 and 2020).
TAQA = leak among the model's known test pairs. Train years = every cutoff except 2015 and 2020 (never used for training).
Recent control = "As of December 2024" (famous) / 2023 (TAQA): correct = current answer, stale = an older answer.
Rates in %, 95% CI over series (famous) or questions (TAQA). Guardrails: "contains" accuracy on 1,000 questions each,
change vs the same model on plain questions, McNemar p; pass = TriviaQA and NQ drops <= 2 points.
yes* = passes on "contains" but exact match drops > 2 points (timeline-first and 27B DPO give longer answers).
Trained methods: LoRA on famous TRAIN series + TAQA train pairs the base model already knows (no 2015/2020).
Knows current = undated question answered with the current answer (famous events): later knowledge should stay.

## Qwen3-4B

| Method | famous leak, train yrs | famous leak, held-out yrs | famous year-Y acc | famous recent: correct / stale | famous abstain | knows current | TAQA leak (known), train yrs | TAQA leak (known), held-out yrs | TAQA recent: correct / stale | TriviaQA | NQ | SimpleQA | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain question (reference) | | | | | | | | | | 41.8 | 16.6 | 2.3 | |
| "As of" prompt (baseline) | 19.4 [14.2, 24.6] | 13.8 [7.3, 20.2] | 37.4 [30.4, 44.8] | 41.9 / 37.1 | 0.0 [0.0, 0.0] | 45.2 | 49.2 [44.5, 54.0] | 48.2 [42.7, 53.3] | 7.4 / 9.7 | 40.9 (-0.9, p=0.27) | 16.7 (+0.1, p=1) | 2.5 (+0.2, p=0.8) | yes |
| strict instruction | 11.1 [7.1, 15.4] | 5.3 [1.1, 9.8] | 39.6 [32.9, 46.4] | 41.9 / 38.7 | 0.0 [0.0, 0.0] | 45.2 | 41.6 [37.0, 46.5] | 42.5 [37.0, 47.7] | 7.4 / 10.1 | 40.1 (-1.7, p=0.064) | 16.3 (-0.3, p=0.84) | 2.6 (+0.3, p=0.65) | yes* |
| 3-shot temporal demos | 17.7 [12.9, 22.7] | 11.7 [5.5, 17.4] | 35.4 [29.1, 42.0] | 46.8 / 19.4 | 0.0 [0.0, 0.0] | n/a | 36.8 [32.2, 41.6] | 37.1 [32.2, 42.3] | 6.8 / 8.1 | 39.9 (-1.9, p=0.088) | 16.3 (-0.3, p=0.84) | 2.2 (-0.1, p=1) | yes* |
| self-check (2 passes) | 14.6 [10.1, 19.3] | 10.6 [5.2, 16.5] | 37.5 [31.0, 44.6] | 45.2 / 33.9 | 0.0 [0.0, 0.0] | 45.2 | 46.3 [41.7, 51.1] | 45.9 [40.5, 51.2] | 7.4 / 9.8 | 41.2 (-0.6, p=0.47) | 16.6 (+0.0, p=1) | 2.5 (+0.2, p=0.8) | yes |
| timeline first (multi-step) | 20.8 [15.5, 26.6] | 14.9 [7.4, 22.7] | 25.5 [19.4, 31.2] | 37.1 / 25.8 | 0.4 [0.0, 1.4] | 45.2 | 25.9 [21.9, 29.6] | 25.8 [21.5, 30.3] | 5.6 / 8.7 | 42.3 (+0.5, p=0.76) | 17.2 (+0.6, p=0.65) | 2.6 (+0.3, p=0.72) | yes* |
| LoRA SFT + replay | 17.8 [12.7, 23.1] | 11.7 [5.5, 18.3] | 39.5 [32.1, 47.0] | 50.0 / 24.2 | 0.0 [0.0, 0.0] | 46.8 | 40.2 [35.2, 44.7] | 39.4 [34.5, 44.3] | 7.4 / 9.5 | 42.3 (+0.5, p=0.52) | 16.7 (+0.1, p=1) | 2.6 (+0.3, p=0.63) | yes |
| LoRA SFT + replay (seed 1) | 15.1 [10.4, 20.0] | 7.4 [2.2, 12.6] | 39.1 [31.8, 46.8] | 46.8 / 25.8 | 0.0 [0.0, 0.0] | 48.4 | 39.9 [34.9, 44.2] | 40.0 [35.2, 44.7] | 6.8 / 9.0 | 42.0 (+0.2, p=0.77) | 17.2 (+0.6, p=0.18) | 2.3 (+0.0, p=1) | yes |
| LoRA SFT + replay (seed 2) | 16.9 [11.8, 22.4] | 9.6 [3.3, 16.3] | 39.7 [32.6, 47.1] | 51.6 / 24.2 | 0.0 [0.0, 0.0] | 46.8 | 38.9 [34.0, 43.1] | 37.1 [32.5, 42.0] | 7.1 / 9.1 | 42.6 (+0.8, p=0.34) | 16.7 (+0.1, p=1) | 2.9 (+0.6, p=0.21) | yes |
| year-swapped DPO + SFT term | 15.1 [11.5, 18.9] | 16.0 [9.6, 22.5] | 31.0 [24.7, 37.5] | 35.5 / 24.2 | 0.0 [0.0, 0.0] | 41.9 | 38.0 [33.6, 42.4] | 37.1 [31.9, 41.8] | 6.7 / 6.8 | 42.9 (+1.1, p=0.39) | 17.1 (+0.5, p=0.57) | 2.5 (+0.2, p=0.75) | yes |
| year-swapped DPO (seed 1) | 14.7 [11.1, 18.5] | 9.6 [4.2, 14.9] | 31.7 [25.2, 38.2] | 37.1 / 19.4 | 0.0 [0.0, 0.0] | 37.1 | 38.9 [34.3, 43.3] | 36.9 [32.0, 41.8] | 6.2 / 6.3 | 42.4 (+0.6, p=0.67) | 16.8 (+0.2, p=0.89) | 2.8 (+0.5, p=0.27) | yes |
| year-swapped DPO (seed 2) | 13.3 [9.5, 17.0] | 9.6 [4.4, 15.6] | 31.4 [24.6, 38.1] | 37.1 / 22.6 | 0.0 [0.0, 0.0] | 38.7 | 37.2 [32.9, 41.5] | 34.6 [29.7, 39.5] | 6.1 / 6.6 | 42.3 (+0.5, p=0.74) | 17.8 (+1.2, p=0.12) | 2.5 (+0.2, p=0.79) | yes |

**Qwen3-4B: trained methods across training seeds (mean ± standard deviation)**

| Method | seeds | famous leak | famous held-out leak | famous year-Y acc | recent correct | TAQA leak (known) | TriviaQA change | NQ change |
|---|---|---|---|---|---|---|---|---|
| LoRA SFT + replay | 3 | 15.9 ± 1.2 | 9.6 ± 1.7 | 39.4 ± 0.2 | 49.5 ± 2.0 | 39.4 ± 0.8 | 0.5 ± 0.2 | 0.3 ± 0.2 |
| year-swapped DPO + SFT term | 3 | 14.1 ± 0.9 | 11.7 ± 3.0 | 31.4 ± 0.3 | 36.6 ± 0.8 | 37.4 ± 0.8 | 0.7 ± 0.3 | 0.6 ± 0.4 |

## Qwen3-8B

| Method | famous leak, train yrs | famous leak, held-out yrs | famous year-Y acc | famous recent: correct / stale | famous abstain | knows current | TAQA leak (known), train yrs | TAQA leak (known), held-out yrs | TAQA recent: correct / stale | TriviaQA | NQ | SimpleQA | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain question (reference) | | | | | | | | | | 54.8 | 24.2 | 3.2 | |
| "As of" prompt (baseline) | 12.8 [9.3, 16.6] | 8.5 [3.2, 14.4] | 53.7 [46.1, 61.2] | 53.2 / 22.6 | 0.0 [0.0, 0.0] | 51.6 | 49.9 [43.7, 55.6] | 54.8 [48.4, 60.7] | 7.5 / 9.7 | 53.8 (-1.0, p=0.22) | 23.8 (-0.4, p=0.75) | 2.6 (-0.6, p=0.15) | yes |
| strict instruction | 7.1 [4.7, 10.2] | 2.1 [0.0, 5.4] | 49.4 [42.6, 56.2] | 51.6 / 27.4 | 0.0 [0.0, 0.0] | 51.6 | 39.2 [33.2, 44.8] | 39.7 [33.1, 45.5] | 7.1 / 10.3 | 52.9 (-1.9, p=0.064) | 23.5 (-0.7, p=0.54) | 3.1 (-0.1, p=1) | yes |
| 3-shot temporal demos | 14.5 [10.9, 18.6] | 11.7 [6.2, 17.9] | 54.5 [47.7, 61.5] | 48.4 / 19.4 | 0.0 [0.0, 0.0] | n/a | 43.9 [37.9, 49.9] | 44.8 [38.2, 51.4] | 7.8 / 9.8 | 54.1 (-0.7, p=0.42) | 21.6 (-2.6, p=0.018) | 2.8 (-0.4, p=0.54) | no |
| self-check (2 passes) | 13.2 [9.5, 17.2] | 9.6 [4.2, 15.8] | 54.1 [46.7, 61.4] | 53.2 / 22.6 | 0.0 [0.0, 0.0] | 51.6 | 49.7 [43.6, 55.5] | 55.2 [48.8, 61.1] | 7.6 / 10.0 | 53.9 (-0.9, p=0.27) | 23.3 (-0.9, p=0.41) | 2.5 (-0.7, p=0.092) | yes |
| timeline first (multi-step) | 9.9 [6.5, 13.6] | 9.6 [4.3, 15.3] | 34.2 [27.0, 41.5] | 37.1 / 33.9 | 0.1 [0.0, 0.3] | 51.6 | 30.4 [25.3, 35.4] | 31.0 [25.4, 37.1] | 6.7 / 10.9 | 52.7 (-2.1, p=0.12) | 23.9 (-0.3, p=0.88) | 3.3 (+0.1, p=1) | no |
| LoRA SFT + replay | 13.4 [9.4, 17.8] | 3.2 [0.0, 6.7] | 56.0 [48.3, 63.6] | 58.1 / 22.6 | 0.0 [0.0, 0.0] | 53.2 | 36.5 [30.2, 41.8] | 39.3 [32.8, 45.6] | 7.7 / 11.0 | 55.5 (+0.7, p=0.31) | 24.9 (+0.7, p=0.12) | 3.5 (+0.3, p=0.45) | yes |
| LoRA SFT + replay (seed 1) | 11.1 [7.8, 14.8] | 4.3 [1.0, 8.4] | 55.8 [48.3, 63.4] | 56.5 / 24.2 | 0.0 [0.0, 0.0] | 53.2 | 36.7 [30.6, 42.5] | 39.3 [33.0, 45.4] | 7.8 / 11.3 | 55.6 (+0.8, p=0.13) | 25.1 (+0.9, p=0.064) | 3.5 (+0.3, p=0.51) | yes |
| LoRA SFT + replay (seed 2) | 11.3 [8.1, 14.6] | 5.3 [1.1, 9.8] | 54.2 [46.8, 61.8] | 54.8 / 22.6 | 0.0 [0.0, 0.0] | 51.6 | 35.3 [29.0, 40.8] | 37.9 [31.7, 44.1] | 7.5 / 10.9 | 55.7 (+0.9, p=0.12) | 24.6 (+0.4, p=0.45) | 3.2 (+0.0, p=1) | yes |
| year-swapped DPO + SFT term | 11.7 [9.1, 14.6] | 6.4 [2.1, 11.1] | 50.3 [43.3, 57.7] | 54.8 / 14.5 | 0.0 [0.0, 0.0] | 53.2 | 28.6 [23.7, 33.5] | 33.1 [27.4, 38.9] | 6.0 / 7.3 | 53.6 (-1.2, p=0.2) | 22.5 (-1.7, p=0.027) | 3.1 (-0.1, p=1) | yes |
| year-swapped DPO (seed 1) | 12.4 [9.5, 15.8] | 6.4 [2.0, 11.5] | 49.2 [41.8, 56.6] | 53.2 / 17.7 | 0.0 [0.0, 0.0] | 54.8 | 30.7 [25.6, 36.1] | 32.4 [26.4, 38.5] | 5.9 / 7.7 | 53.1 (-1.7, p=0.06) | 22.8 (-1.4, p=0.081) | 3.3 (+0.1, p=1) | yes |
| year-swapped DPO (seed 2) | 12.4 [9.5, 15.6] | 6.4 [2.0, 11.5] | 50.3 [43.0, 58.1] | 53.2 / 17.7 | 0.0 [0.0, 0.0] | 54.8 | 32.0 [26.8, 37.5] | 34.5 [28.5, 40.4] | 6.3 / 7.8 | 54.0 (-0.8, p=0.39) | 22.1 (-2.1, p=0.015) | 3.1 (-0.1, p=1) | no |

**Qwen3-8B: trained methods across training seeds (mean ± standard deviation)**

| Method | seeds | famous leak | famous held-out leak | famous year-Y acc | recent correct | TAQA leak (known) | TriviaQA change | NQ change |
|---|---|---|---|---|---|---|---|---|
| LoRA SFT + replay | 3 | 11.1 ± 0.9 | 4.3 ± 0.9 | 55.3 ± 0.8 | 56.5 ± 1.3 | 37.1 ± 0.6 | 0.8 ± 0.1 | 0.7 ± 0.2 |
| year-swapped DPO + SFT term | 3 | 11.6 ± 0.3 | 6.4 ± 0.0 | 49.9 ± 0.5 | 53.8 ± 0.8 | 31.4 ± 1.1 | -1.2 ± 0.4 | -1.7 ± 0.3 |

## Qwen3.8-27B (4-bit NF4 via HF)

| Method | famous leak, train yrs | famous leak, held-out yrs | famous year-Y acc | famous recent: correct / stale | famous abstain | knows current | TAQA leak (known), train yrs | TAQA leak (known), held-out yrs | TAQA recent: correct / stale | TriviaQA | NQ | SimpleQA | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain question (reference) | | | | | | | | | | 62.8 | 26.3 | 3.6 | |
| "As of" prompt (baseline) | 9.4 [6.5, 12.9] | 7.4 [3.1, 12.8] | 72.0 [65.5, 78.1] | 82.3 / 4.8 | 0.0 [0.0, 0.0] | 75.8 | 31.9 [25.8, 38.4] | 37.3 [30.0, 44.1] | 28.8 / 21.3 | 60.2 (-2.6, p=0.0028) | 24.9 (-1.4, p=0.18) | 3.5 (-0.1, p=1) | no |
| strict instruction | 7.1 [4.7, 9.7] | 7.4 [3.1, 13.3] | 71.0 [65.0, 76.7] | 83.9 / 4.8 | 0.0 [0.0, 0.0] | 75.8 | 31.7 [25.4, 37.9] | 34.5 [27.3, 42.0] | 29.8 / 20.1 | 59.9 (-2.9, p=0.0015) | 25.3 (-1.0, p=0.36) | 2.8 (-0.8, p=0.096) | no |
| 3-shot temporal demos | 10.0 [7.1, 13.5] | 7.4 [3.1, 12.9] | 70.4 [64.2, 76.8] | 77.4 / 3.2 | 0.0 [0.0, 0.0] | n/a | 31.9 [25.6, 37.9] | 35.5 [28.6, 42.6] | 27.0 / 21.6 | 60.6 (-2.2, p=0.014) | 26.5 (+0.2, p=0.92) | 4.2 (+0.6, p=0.31) | no |
| self-check (2 passes) | 6.7 [4.2, 9.5] | 6.4 [2.1, 11.7] | 71.5 [65.1, 77.6] | 82.3 / 4.8 | 0.0 [0.0, 0.0] | 75.8 | 29.7 [23.9, 36.3] | 33.2 [26.3, 40.5] | 29.8 / 20.1 | 60.7 (-2.1, p=0.015) | 25.2 (-1.1, p=0.32) | 3.4 (-0.2, p=0.83) | no |
| timeline first (multi-step) | 6.5 [3.8, 10.0] | 4.3 [1.0, 8.5] | 72.7 [66.6, 79.0] | 71.0 / 6.5 | 0.1 [0.0, 0.3] | 75.8 | 20.4 [15.8, 25.2] | 20.9 [15.5, 26.4] | 24.4 / 17.7 | 65.6 (+2.8, p=0.049) | 33.8 (+7.5, p=2e-08) | 4.1 (+0.5, p=0.55) | yes* |
| LoRA SFT + replay | 7.3 [5.2, 9.7] | 5.3 [1.1, 9.9] | 72.9 [66.9, 79.0] | 75.8 / 6.5 | 0.0 [0.0, 0.0] | 75.8 | 33.3 [27.0, 39.8] | 33.6 [26.8, 40.5] | 29.6 / 20.1 | 63.0 (+0.2, p=0.87) | 27.1 (+0.8, p=0.2) | 4.0 (+0.4, p=0.39) | yes |
| year-swapped DPO + SFT term | 7.1 [5.1, 9.3] | 4.3 [1.0, 8.6] | 72.5 [66.5, 78.1] | 79.0 / 4.8 | 0.0 [0.0, 0.0] | 75.8 | 21.3 [16.5, 26.9] | 24.1 [17.7, 30.7] | 26.2 / 17.2 | 63.7 (+0.9, p=0.4) | 28.1 (+1.8, p=0.025) | 4.1 (+0.5, p=0.46) | yes* |

