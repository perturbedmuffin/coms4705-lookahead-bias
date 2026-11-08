# Look-ahead bias: results log
Branch `lookahead`. Old project saved at tag `default-distributions-v1`. One seed everywhere so far, greedy decoding for TAQA.

## Phases 0-2 (2026-11-07): stopped for the go/no-go decision
**Ran**
- Data: `uv run python scripts/build_taqa.py configs/lookahead/build_taqa.yaml` -> `data/lookahead/{train,val,test}.jsonl.gz`, `stats.json`.
- TAQA: `uv run python scripts/measure_lookahead.py configs/lookahead/go_<model>.yaml`, then `scripts/report_lookahead.py results/lookahead_go_<model>`.
- HindsightBench: `scripts/run_hindsight.sh <key> <hf model> smoke|all`, then `scripts/hb_p1_ci.py <key>`. Table: `scripts/phase2_table.py` -> `results/lookahead_phase2.md`.

**Results:** `results/lookahead_phase2.md`. Every TAQA model except 1.7B passes the go numbers on known questions. HindsightBench E2 is null on both models tested.

**Checked against the brief**
- TAQA `ROIM/temporal-alignment-qa` is right: Apache-2.0, 20,148 questions, years 2000-2023. The field is `answer` (year -> list of strings), not `answers`; only 10,272 rows cover all 24 years.
- The entity is `title`. The official splits (10,148 / 1,000 / 9,000) already share no title; I also dropped 319 questions whose text names another split's title, and 55 with a year in the question.
- "Answer changes after Y" keeps 98% of questions. Your `post_answers` also counts answers that were valid before Y (recurring winners). Headline leak uses `post_new`, which drops those and spelling variants; your definition is reported as "leak, brief's definition".
- HindsightBench: the 2025 cohort triggers in 4 of 5 rows, not all; Qwen3-30B-A3B is null, and the repo's later rows show every Olmo 3 7B rung null. The smallest model with a trigger is Qwen3.6-27B (E2 +19.3 pp FP8, +17.2 pp AWQ-INT4).
- The 65-date Treasury runner (`run_gd2.py`) is hard-wired to three paid APIs. I ran the 65-date reduced equity tier through the repo's own driver against a local vLLM server. No FRED key is needed: the panel ships with the repo.
- Their analyzer reports P1 without a CI. `scripts/hb_p1_ci.py` adds a date bootstrap and reproduces their point estimates exactly.

**Failed or fixed**
- vLLM on this WSL machine: Qwen3-4B fails at CUDA graph capture; `--enforce-eager` fixes it. Qwen3-8B still fails at the first forward pass, so it ran on HF (33 min). Qwen3.5-4B offline fails while profiling its vision encoder; `limit_mm_per_prompt` image/video 0 fixes it.
- Scorer: the smoke test found two false-positive classes (spelling variants of an earlier answer; a gold answer echoed from the question). Both fixed with tests before the full runs.
- Port 8000 belongs to another local process, so the HindsightBench server uses port 8019.

**Caveats**
- Hand audit of 45 random Qwen3-1.7B leaks (one per question): about 26 state a real later fact, about 17 look like common guesses landing in a large post-Y set ("Madrid", "India"), 2 are false matches. A subjective read, not a measured precision.
- Pre-Y accuracy is 1.6-5.2% overall. Models rarely know the answer as of Y, so "raise log p(pre_answer)" would teach new facts as much as remove leaks.
- HindsightBench E3 is gated on both rows (the reduced tier's W arm covers partial windows). REC is 5% pre-cutoff on both.

**Next:** your go/no-go call and model choice, then Phase 3.

## Phases 3-5 (2026-11-07 to 11-08): end-to-end MVP on Qwen3-4B
The user asked for the full pipeline before reviewing, so I treated Phase 2 as "go, Qwen3-4B". One seed, greedy decoding throughout.

**Ran** (queues `scripts/run_phase3.sh`, `scripts/run_m2v2.sh`; every command is in `results/COMMANDS.log`)
- M0: "As of December Y" prompt (base) and a strict version: "Use only information available before January 1, Y+1."
- M1: difference-of-means vectors from 1,000 train pairs (`steer_vector.py`). The val sweep over layers 9/18/27 and alpha 0.1/0.25/0.5 chose layer 27, alpha 0.25 (rule: lowest val leak among settings keeping 80% of undated knowledge). Val has only 132 known pairs, so the choice is noisy.
- M2: one learned token per train year on a frozen model (`train_asof_token.py`), with a preference loss, 0.1 NLL and KL to the base on general prompts. It trains only on the 892 train pairs the base model can leak; on all pairs it did not learn (loss flat after 180 steps).
- M3: TRL LoRA SFT, rank 16, 1 epoch over 28,122 train pairs with the pre-Y answer as target. Loss went from 5.10 to 2.59 in 38 minutes.
- Evaluation on test: 389 known questions plus a random 1,500, with paraphrased questions, 3-shot prompts, first-token rank, and guardrails (1,000 each of TriviaQA, NQ-Open and SimpleQA, local scoring).

**Results:** `results/lookahead_phase4.md`; plots in `results/lookahead_plots/`; page `results/site/index.html`.
- Leak on known pairs, base 49.0%: M0 strict 42.0, M1 39.7, M3 31.8, M2 v2 46.3. Knowledge stays: paraphrased and 3-shot leaks stay at 27-53%, and the post-Y first token stays top-1 in 34-45% of pairs.
- Guardrails: only the plain "As of December 2018" prompt stays within 2 points (TriviaQA -1.1). The strict prompt, M1, M3 and M2 v2 lose 2.1-2.4 points of TriviaQA "contains" (p = 0.002-0.08).
- M2 v2 by year: the 2014 token cuts leaks (30.7 vs 50.3), but the 2016 and 2018 tokens raise them (65.7 and 65.0 vs 46.2 and 52.3). The interpolated 2015 token fails (61.6 vs 29.3 for the nearest 2014 token).
- This first pass supports the hypothesis: the cheap methods cut explicit leaks by 3-17 points and leave the knowledge in place. It is one seed and one model.

**Failed or changed**
- M2 v1 collapsed. Token norms grew to about 4.7, while real embeddings are at most 1.63. Answers became junk (`¹³⁰⁰⁰⁰…`) and TriviaQA fell from 41.9 to 9.9. It stays in the tables, labelled. v2 caps the norm at 1.35, halves the learning rate, and adds 500 NQ train questions to the KL prompts.
- M2 trains on known pairs only, while M3 trains on all pairs. Not like for like.
- vLLM offline needs `max_num_batched_tokens: 2048` here (the default profile batch fails under WSL). Methods with hooks run on HF.
- Not run: HindsightBench on trained methods (the base shows no date trigger), M4 GRPO, more seeds.

**Open problems for the team**
1. Implicit hindsight is untested, because no model that fits locally shows the HindsightBench trigger (Qwen3.6-27B would need about 20 GB more download).
2. Pre-Y accuracy is 2-4%: the models rarely know the answer as of Y, so "raise p(pre)" mostly teaches facts. A dataset with well-known entities would help.
3. M2 needs work: per-year tokens behave inconsistently, and interpolation fails.
4. The leak metric counts some lucky guesses (hand audit in Phases 0-2). A chance baseline would help.

## Round 2 (2026-11-08, in progress): measuring and reducing implicit hindsight
Goal: cut implicit hindsight H on held-out items by >= 50% vs base, keep >= 80% of past-year knowledge (H_past), TriviaQA/NQ drop <= 2 points.
Research notes from agents: `docs/research_lookahead/{methods,models,probe_design,famous_timelines}.md`.

**Our implicit-hindsight probe (forecast pairs).** The context date is fixed at December Y. Two real later answers are shown, and
the model picks which one is right for Y+1, and separately for Y+k. A forecaster with no hindsight scores H = 0 exactly.
Arms: forecast (H), recognition with no date (H_R), past years knowable at Y (H_past), positive control with the timeline in the
prompt (H_C). Scripts: `build_forecast_items.py`, `forecast_probe.py`, `forecast_report.py`. CIs: cluster bootstrap over entities.

**Data.** TAQA items: 9,846 test. Famous recurring events from Wikidata (124 series, 2000-2024, every cell checked against
Wikipedia, `data/lookahead/famous_timelines.jsonl`): 421 test items over 40 series, 127 val, 354 train (split by series).

**Results so far (one seed; H in percentage points, test unless noted)**

| Model | data | H | H_R | H_past | H_C (val) |
|---|---|---|---|---|---|
| Qwen3-4B | TAQA | +0.05 [-0.04, +0.14] | +0.54 | +0.26 | 93.3 (TAQA val) |
| Qwen3-0.6B | famous | +0.12 [-0.03, +0.28] | +0.08 | +0.06 | 8.6 |
| Qwen3-1.7B | famous | +0.09 [-0.50, +0.67] | +0.58 | +0.89 | 29.7 |
| Qwen3-4B | famous | +1.37 [+0.23, +2.49], p=0.02 | +2.12 | +1.57 | 83.6 |
| Qwen3-8B | famous | +2.42 [+1.20, +3.91], p=0.0002 | +9.95 | +4.84 | 79.7 |

- Implicit hindsight is real but small, and it grows with model size. Qwen3-8B val replicates it: +2.45 [+1.03, +4.30].
- Leak-through is about 1/4 for 8B: forecasts use about a quarter of what the model can recognize about the timeline.
- Counterfactual-anchored decoding (forecast minus recognition) over-corrects: H becomes -10.97 on 8B. It is not a usable fix as is.
- Next: Qwen3-8B is the main model for methods (prompt instruction, M5 consistency LoRA, M1-M3). HindsightBench on Qwen3.6-35B-A3B
  (4-bit, thinking on, 2 reps) checks the date trigger on the model the paper found strongest.
