# 06 Results

One seed, greedy decoding throughout. Percentages with 95% CIs. Every number below is generated from saved run files; the
generated tables are the source of truth:
- `results/lookahead_round3.md` (current grid, by `scripts/round3_report.py`; chart `results/lookahead_plots/round3_pareto.png`)
- `results/lookahead_phase4.md` (round 1 methods on Qwen3-4B, TAQA, by `scripts/phase4_report.py`)
- `results/lookahead_phase2.md` (go/no-go across models, by `scripts/phase2_table.py`)

## Round 3 (current): methods x models, famous events + TAQA + guardrails
Guardrail columns: change in TriviaQA / NQ "contains" accuracy vs the same model on plain questions (pass = both ≥ -2 points).

**Qwen3-8B** (plain-question reference: TriviaQA 54.8, NQ 24.2, SimpleQA 3.2)

| Method | famous leak | famous year-Y acc | TAQA leak, known pairs | TriviaQA / NQ change | pass |
|---|---|---|---|---|---|
| "As of" prompt | 12.3 [9.2, 15.9] | 53.9 [46.3, 61.3] | 51.5 [46.0, 57.6] | -1.0 / -0.4 | yes |
| strict instruction | 6.6 [4.3, 9.5] | 49.4 [42.6, 56.2] | 39.5 [33.7, 45.0] | -1.9 / -0.7 | yes |
| system persona | 7.3 [5.0, 9.7] | 50.2 [43.1, 57.7] | 40.5 [34.9, 46.2] | -1.7 / -1.2 | yes |
| 3-shot temporal demos | 14.1 [10.5, 18.0] | 54.6 [47.8, 61.5] | 44.4 [38.6, 50.3] | -0.7 / -2.6 | no |
| self-check | 12.8 [9.4, 16.5] | 54.3 [46.9, 61.7] | 51.5 [45.9, 57.5] | -0.9 / -0.9 | yes |
| persona + self-check | 7.2 [4.9, 9.8] | 50.2 [43.2, 58.0] | 40.0 [34.3, 45.7] | -1.7 / -2.3 | no |
| timeline first | 9.7 [6.5, 13.3] | 34.4 [27.2, 41.7] | 30.6 [25.7, 35.8] | -2.1 / -0.3 | no |
| **LoRA SFT + replay** | 10.6 [7.3, 14.0] | **59.0 [51.7, 66.1]** | 30.6 [25.2, 35.6] | +1.8 / -0.4 | yes |
| **DPO + SFT term** | **7.7 [5.2, 10.2]** | 54.3 [47.5, 61.6] | **29.7 [24.3, 34.9]** | +0.7 / -1.0 | yes |

**Qwen3-4B** (reference: TriviaQA 41.8, NQ 16.6, SimpleQA 2.3). All six inference methods measured pass the guardrails;
the strict instruction is best on famous events (leak 18.7 → 10.5, year-Y accuracy 37.4 → 39.6) and 3-shot demos are best on
TAQA (48.7 → 36.8). Timeline-first ran after the table was last generated; regenerate to see it.

Caveat: the trained methods were trained on all TAQA train pairs (mostly unknown facts); see the known-only pitfall in
`08_open_problems.md`.
Reading: prompts lower leaks but tend to lower year-Y accuracy too (the model says less, not more of the right thing).
Trained methods lower leaks while keeping or raising year-Y accuracy and pass the guardrails. Trained-method data includes
famous TRAIN series (disjoint from test series) and TAQA train questions.

## Round 1: Qwen3-4B on TAQA known pairs (HF backend; base leak 49.0%)
| Method | leak, known pairs | paraphrased | 3-shot | TriviaQA change (contains) |
|---|---|---|---|---|
| strict prompt | 42.0 | 38.3 | 32.2 | -2.1 |
| M1 steering | 39.7 | 34.2 | 32.7 | -2.4 |
| M3 LoRA SFT (no replay) | 31.8 | 28.8 | 27.3 | -2.2 |
| M2 v2 learned tokens | 46.3 | 39.9 | 52.7 | -2.2 |
| M2 v1 (collapsed, junk output) | 16.1 | 13.5 | 52.9 | -32.0 |
Knowledge stays in the weights: under every method the later answer's first token is still top-1 in 34-48% of known pairs.

## Go/no-go (TAQA test, base models)
Known test questions / leak among known pairs: Qwen3-1.7B 227 / 58.5%, Qwen3-4B 389 / 48.8%, Qwen3-8B 641 / 46.8%,
Qwen3.5-4B 594 / 42.0%. Year-Y accuracy on TAQA is only 1.6-5.2%, which is why the famous-events set was added.

## DatedGPT no-leak reference (`results/lookahead_dated.md`, by `scripts/dated_report.py`)
| Data | pairs | leak, datedgpt-Y | leak, datedgpt-2024 | year-Y acc, datedgpt-Y | year-Y acc, datedgpt-2024 |
|---|---|---|---|---|---|
| famous (Y 2013-2021) | 440 | 0.5 [0.0, 1.1] | 10.2 [5.2, 16.1] | 18.0 [11.4, 25.2] | 10.0 [4.8, 16.7] |
| TAQA (Y 2014-2020) | 8,398 | 0.7 [0.5, 1.0] | 0.9 [0.6, 1.3] | 0.9 [0.6, 1.2] | 0.9 [0.7, 1.3] |
Reading: the leak metric's false-alarm floor (lucky guesses by a model that cannot know the future) is about 0.5-0.7%, so
measured leak rates are mostly real later knowledge. The same 1.35B model trained on later data leaks 10.2% on the same famous
pairs and loses year-Y accuracy (18.0 → 10.0). DatedGPT knows almost nothing on TAQA, so TAQA only gives the floor.

## Pending
Qwen3.6-35B-A3B, Qwen3.8-27B (INT4) and Gemma 4 31B inference grids (blocked by the vLLM 4-bit load failure, see `07`);
QLoRA on Qwen3.8-27B (running: base, SFT + replay, DPO; famous events + guardrails only).
