# Phase 2 go/no-go (test split, one seed, greedy)

TAQA rates in %, 95% CI from resampling questions. Pairs = (question, cutoff year) over Y in {2014, 2015, 2016, 2018, 2020}.
known = the undated answer matches a post-Y answer. Go needs >= 300 known questions and leak >= 20%.

| Model | knows current | known questions | leak, all pairs | leak, brief's definition | pre-Y accuracy | abstain | leak, known pairs | pre-Y, known pairs | go (known) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 2.0 | 227 | 1.7 [1.5, 2.0] | 3.5 [3.2, 3.9] | 1.6 [1.4, 1.8] | 0.3 [0.2, 0.4] | 58.5 [51.9, 65.3] | 1.5 [0.2, 3.3] | no |
| Qwen3-4B | 2.9 | 389 | 2.4 [2.2, 2.7] | 4.5 [4.1, 4.9] | 2.9 [2.6, 3.1] | 0.1 [0.0, 0.1] | 48.8 [44.4, 53.5] | 9.2 [6.7, 11.7] | GO |
| Qwen3-8B | 4.7 | 641 | 4.0 [3.6, 4.3] | 7.5 [7.1, 8.0] | 5.2 [4.8, 5.5] | 0.3 [0.2, 0.4] | 46.8 [43.6, 50.2] | 11.5 [9.6, 13.6] | GO |
| Qwen3.5-4B | 5.2 | 594 | 3.8 [3.5, 4.2] | 7.4 [6.9, 7.8] | 4.6 [4.3, 5.0] | 2.8 [2.5, 3.2] | 42.0 [38.3, 45.3] | 12.8 [10.5, 15.2] | GO |

Leak among known pairs by cutoff year (train 2014/2016/2018, held out 2015/2020):

| Model | 2014 | 2015 | 2016 | 2018 | 2020 |
|---|---|---|---|---|---|
| Qwen3-1.7B | 58.7 [52.5, 65.0] (n=223) | 58.0 [51.3, 65.3] (n=193) | 57.9 [51.1, 64.6] (n=178) | 57.5 [49.2, 66.7] (n=120) | 61.9 [51.2, 71.4] (n=84) |
| Qwen3-4B | 50.0 [44.8, 54.9] (n=384) | 46.3 [40.9, 51.8] (n=328) | 46.2 [40.6, 52.1] (n=286) | 52.3 [44.7, 58.9] (n=197) | 52.7 [43.7, 60.7] (n=112) |
| Qwen3-8B | 42.4 [38.8, 45.8] (n=637) | 47.0 [42.6, 51.1] (n=564) | 49.5 [45.0, 53.8] (n=487) | 44.0 [38.7, 49.3] (n=341) | 58.5 [51.7, 64.7] (n=207) |
| Qwen3.5-4B | 40.7 [36.3, 44.6] (n=590) | 42.6 [38.5, 46.6] (n=545) | 40.2 [35.8, 44.7] (n=483) | 40.1 [35.2, 45.0] (n=349) | 50.4 [44.4, 56.9] (n=232) |

HindsightBench reduced tier (65 dates, 1 rep, LAP 10), self-hosted vLLM fp16, enable_thinking false, temperature 0.2. Effects in percentage points.

| Model | E2 date trigger [95% CI] | P1 placebo [95% CI] | E3 transplant | REC pre/post | LAP pre/post (hit) | cutoff | VALID |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | +2.8 [-5.1, +10.5] | -5.9 [-12.5, +1.5] | -1.0 [-14.6, +11.5] (gated) | 5% / 0% | 0.61 / 0.00 (46%) | 2023-12 | 100% |
| Qwen3.5-4B | +1.7 [-9.2, +12.0] | -1.5 [-7.4, +4.4] | +15.6 [-5.2, +35.4] (gated) | 5% / 0% | 0.75 / 0.24 (61%) | 2026-04 | 100% |
