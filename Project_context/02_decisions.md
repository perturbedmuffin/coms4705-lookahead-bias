# 02 Decisions (newest first)

Format: date: decision. Why. Consequence for the repo.

- 2026-11-09: **Ruling (made while the owner was away): DPO pairs over every valid pair of training years.** With known-only
  data and nearest-later-year pairs, DPO had ~1,000 pairs, 30 optimizer steps and a reward margin of about 0 (Qwen3-4B -0.04,
  Qwen3-8B +0.01): it did not learn, and its famous-event leak stayed at the baseline (4B 21.2% vs 19.4%, 8B 12.5% vs 12.8%).
  All valid year pairs give 5,324 famous pairs (was 806); still genuine date contrasts from TRAIN series, no test tuning.
  DPO seed 0 is retrained; seeds 1-2 use the same data. Cost if wrong: one DPO retrain per model (about 0.5 GPU-hour).
- 2026-11-08: **Self-check and timeline-first restored** (owner): kept as methods that did not work, to report as negative
  results next to the 4 main methods. Persona and persona + self-check stay dropped.
- 2026-11-08: **At most 4 methods plus the baseline:** strict instruction, 3-shot temporal demos, LoRA SFT + replay,
  year-swapped DPO. Dropped (code, configs, results deleted): system persona (about equal to strict), self-check (no gain on
  Qwen3-8B: 12.8% vs 12.3% leak), persona + self-check (failed NQ guardrail on 8B), timeline-first (year-Y accuracy 53.9% →
  34.4% on 8B, failed TriviaQA). The persona prompt stays only inside the known-only filter. Prompt methods run on the base
  model; trained methods use the plain "As of" prompt (no combinations).
- 2026-11-08: **Training/evaluation design v2 (owner's decisions, implemented):** (1) year-swapped DPO is the main DPO variant;
  (2) recent-date control ("As of December 2024", TAQA 2023: the current answer is correct) reported for every method;
  (3) cutoff years 2015 and 2020 excluded from all training, results reported for train years and held-out years separately;
  (4) fine-tuning data = famous-event TRAIN series + TAQA train pairs the base model already knows (known-only filter);
  (5) SFT + replay and DPO on Qwen3-4B and Qwen3-8B; Qwen3.8-27B as far as the GPU allows; Qwen3.6-35B-A3B dropped.
  Greedy decoding, thinking off. Earlier 8B SFT/DPO results (trained on all TAQA pairs incl. 2015/2020) were deleted.
- 2026-11-08: **IMPORTANT pitfall: training on facts the model does not know.** (Resolved by design v2 above; kept as the reason.) The trained methods (SFT + replay, DPO) use all
  TAQA train pairs, but the base model knows the year-Y answer for only about 3% of TAQA questions. Most SFT targets are
  therefore new facts, which mixes "answer as of the date" with "memorize unknown facts" and risks more made-up answers
  (Gekhman et al. 2024, "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?", arXiv 2405.05904; verify before
  citing). Preferred design (owner agrees, untested): **famous events + known-only TAQA**, i.e. train only on pairs where the
  base model answers the plain history question correctly ("Who was X in December Y?") and gives a later answer when asked
  undated. Current course is kept for now; existing trained results were produced with all TAQA pairs and must be read with
  this in mind. See `08_open_problems.md`.
- 2026-11-08: **Large 4-bit models via HF/QLoRA while vLLM's 4-bit load is broken here.** Qwen3.8-27B is trained and evaluated
  as a 4-bit NF4 model through bitsandbytes (installed); its 7 inference-method grid waits for vLLM to load again.
- 2026-11-08: **No backwards compatibility.** Work killed by a decision is deleted, not archived; this file keeps one line. (Owner's instruction.)
- 2026-11-08: **Context lives in `Project_context/`.** Root `ENV.md`, `RESULTS_lookahead.md` and `docs/` were folded into it and deleted.
- 2026-11-08: **DatedGPT as the no-leak reference** (not a benchmark). Each `datedgpt-Y-instruct` (1.35B, data up to Y) answers only
  year-Y questions; its "leaks" are lucky guesses, the false-alarm floor of the leak metric. `datedgpt-2024` on the same
  questions gives leakage at matched size. Questions are not tailored to DatedGPT. No license is stated: cite, do not redistribute.
- 2026-11-08: **gpt-oss-20b excluded.** Its reasoning cannot be turned off (template offers Low/Medium/High only) and its template
  injects "Current date: <today>" and "Knowledge cutoff: 2024-06", which conflicts with "As of Y" prompts. Weights remain in the
  HF cache (26 GB), not used.
- 2026-11-08: **Model lineup = strongest that fit a 3090:** Qwen3-4B, Qwen3-8B, Qwen3.6-35B-A3B (AWQ 4-bit), Qwen3.8-27B (INT4,
  newest Qwen that fits; Qwen3.8's other sizes are 180B and 2.4T), Gemma 4 31B (int4). Source: `research/models_explicit.md`.
- 2026-11-08: **Tune a bigger model with QLoRA** (Qwen3.8-27B, fallback Qwen3.5-9B): planned; needs `bitsandbytes` (not yet installed).
- 2026-11-08: **Famous-events data added** because TAQA is too obscure (Qwen3-4B knows the year-Y answer for about 3% of TAQA
  questions vs 37% of famous-event questions). Both datasets are reported.
- 2026-11-08: **Team decision: explicit leaks only; implicit hindsight dropped until the TA conversation.** Deleted: the forecast-pair
  probe, HindsightBench runner and results, consistency training, their research notes. One-line record of what it found:
  on famous events, a counterbalanced forecast probe showed implicit hindsight growing with size (Qwen3-8B +2.4 points
  [+1.2, +3.9], 4B +1.4, 0.6B and 1.7B about 0); HindsightBench E2 was null on Qwen3-4B and Qwen3.5-4B with thinking off.
- 2026-11-08: **M2 learned tokens need a norm cap.** v1 tokens grew to norm 4.7 (real embeddings ≤ 1.63) and broke the model
  (TriviaQA 41.9 → 9.9); v2 caps at 1.35. M2 trains only on pairs the base model can leak (training on all pairs did not learn).
- 2026-11-07: **Go with Qwen3-4B for the first slice** (389 known test questions ≥ 300, leak among known pairs 48.8% ≥ 20%;
  vLLM works on it). The owner then asked for a full end-to-end MVP before reviewing.
- 2026-11-07: **Strict leak definition.** A leak must match an answer that was never valid up to Y (`post_new`), not just any later
  answer: repeat winners and spelling variants of an earlier answer are not evidence of future knowledge. The brief's wider
  definition is still reported as "leak, brief's definition".
- 2026-11-07: **Split by entity** (TAQA `title`; famous events by series), so no entity appears in two splits.
- 2026-11-07: **Pivot to look-ahead bias.** The earlier project (LM default answer distributions) is preserved only at git tag
  `default-distributions-v1` (branch `main`); its ignored outputs sit in `.archive/` pending the owner's decision.
- Standing rules: no paid APIs or keys, no gated models, ask before downloads > 30 GB (lifted for models that fit the GPU),
  never invent numbers, one seed unless stated.
