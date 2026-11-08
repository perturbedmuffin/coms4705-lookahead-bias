# Project Context
_Last updated: 2026-11-08 08:30_

## What We're Working On
ROUND 2 (started 2026-11-08 ~07:00): user asked for a goal to REDUCE implicit hindsight, any strategy, downloads allowed if they
fit a 3090, HindsightBench and an own probe allowed, agents for research and ideation.
Goal: cut implicit hindsight H on held-out test items by >= 50% vs base, keep >= 80% of past-year knowledge (H_past),
TriviaQA/NQ drop <= 2 points.
- Research notes: docs/research_lookahead/{methods,models,probe_design}.md (agents). famous_timelines.md + data/lookahead/famous_timelines.jsonl: a data agent is building them from Wikidata.
- Own probe: forecast pairs (scripts/build_forecast_items.py, forecast_probe.py, forecast_report.py). Context date fixed at Dec Y,
  target year T1=Y+1 vs T2=Y+k; null H = 0. Arms: forecast (F), recognition (R), past (P), positive control (C).
  TAQA val pilot on Qwen3-4B: H +0.11 [-0.16, +0.37], H_C 93 -> probe works, model does not know TAQA timelines.
- Running: TAQA test probe on Qwen3-4B (results/lookahead_fc_test_base); download hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ rev 0cb4bb6c
  (results/logs/download_qwen36_35b.log).
- Next: HindsightBench on the 35B with thinking ON, Qwen sampling defaults, 2 reps of the 65-date window (scripts/run_hindsight.sh with
  HB_SERVE_FLAGS / HB_REPS; flags in docs/research_lookahead/models.md); probe on famous events for Qwen3 0.6B-8B and the 35B;
  methods: prompt instruction (scripts/hb_proxy.py), counterfactual-anchored decoding (computed in forecast_report.py), M5 consistency
  LoRA (scripts/train_consistency.py), M1-M3 again.
- An overseer agent may read this repo; it should not run GPU jobs or edit scripts/src/configs.

## Project Overview
Measure language models' default distributions over categories (Q1), then move them to a target q with GRPO + LoRA (Q2).
Reward: log q(y) - log p(y), invalid = -10. Headline metric: TV to q. Guardrail: TriviaQA/NQ drop <= 2 points.
Plan doc: https://claude.ai/artifact/4yssRnDFY6hGifyVoq5XvX. Stack: uv, Python 3.11, torch, TRL, PEFT, vLLM on WSL2.


Do not delete anything outside this repo. Stay within those limits instead of asking: the user asked for no further input.
Never invent a number; every reported number needs a logged run. Do not change the math in the supplied files.

## Key Paths & Files
- Look-ahead: `src/defaults/lookahead.py` (cutoff records, prompts, classifier), `scripts/build_taqa.py`, `measure_lookahead.py`, `report_lookahead.py`, `run_hindsight.sh`, `hb_p1_ci.py`, `phase2_table.py`, `run_phase2.sh`
- `data/external/taqa`, `data/external/hindsightbench` (git-ignored downloads); `data/lookahead/` built data
- `ENV.md`: exact versions and the GRPO API as read from installed TRL source
- `RESULTS.md`: per-phase report log
- `pyproject.toml`, `uv.lock`: environment (use `uv run`); `.venv-eval`: separate lm-eval venv
- `src/defaults/lm.py`: scoring and sampling; `normalize.py`, `analysis.py`, `heldout.py`, `trl_reward.py`, `common.py`
- `scripts/measure.py`: harness; `train_grpo.py`, `train_supervised.py`, `train_sft.py`: tuning; `bench.sh`, `bench_report.py`: benchmarks
- `docs/research/`: reuse research; `data/BENCHMARKS.md`: benchmark selection

## Architecture & Decisions
- Python 3.11 through `uv`, chosen for vLLM compatibility; miniforge's default is 3.14.
- vLLM runs with VLLM_USE_FLASHINFER_SAMPLER=0. Offline LLM needs max_num_batched_tokens 2048 (the default 8192 profile batch fails
  under WSL with "device not ready"); Qwen3.5 also needs limit_mm_per_prompt image/video 0. Methods with hooks (M1, M2) run on HF.
- Port 8000 is taken by another local process; the HindsightBench vLLM server uses 8019.
- Exact scoring runs in fp32 (bf16 moves log-probs by about 0.1 nats) and sums over surface forms, lowercase included, and all 424 closing-quote tokens.
- Do not run `pkill -f` with a pattern that can match the calling shell; use a bracketed pattern.
- 8 prompts x 16 generations = 128 completions per step, so per-device batch x grad accumulation must equal 128.
- TRL `loss_type` defaults to `dapo`, not `grpo`; choose explicitly in Phase 5.
- Reward log p: the brief says a teacher-forced no-grad pass; the plan doc says reuse sampling log-probs. Follow the brief.
- The machine has 23 GB RAM and 8 CPUs in WSL, set on purpose in `.wslconfig` after a freeze diagnosis. Do not change it.

## Session History
- 2026-11-08: M2 retrained (v1 collapsed: token norms 4.7; v2 caps at 1.35); all Phase 4 evals and the page done.
- 2026-11-07: pivot. Saved old project (tag), built TAQA data, Phase 2 on Qwen3-1.7B/4B/8B and Qwen3.5-4B, HindsightBench reduced tier on Qwen3-4B and Qwen3.5-4B (both E2 null).
- 2026-11-06: read plan doc; built env; wrote ENV.md; stopped at Phase 0 step 4 because the four files are missing.
