# 06 Results

Source of truth (generated, never edit by hand):
- `results/lookahead_round3.md`: every model × method, with CIs and seed spread.
- `results/site/index.html`: one-page summary.
- `results/lookahead_dated.md`: DatedGPT reference.
- `results/lookahead_errors.md`: paired McNemar tests, leak anatomy (year gap, series type, cutoff year), what replaces fixed leaks.
- `results/lookahead_claims.md` (`scripts/verify_claims.py`): proposal claims recomputed from data; `results/lookahead_label_check.md`.
- `results/lookahead_followups.md` (`scripts/followup_report.py`): strict prompt on adapters, change-year probe, reworded dates.
- `results/lookahead_final.md` (`scripts/final_report.py`): GRPO variants, supplied change year, two probe wordings, backend control, exact-match guardrails.
- `results/lookahead_lr.md` (`scripts/lr_report.py`): learning-rate sensitivity, 4B SFT and DPO at ~1/3x and 3x the round-3 rate.
- `results/wikipedia_popularity/report.md` (`scripts/wikipedia_popularity_report.py`): continuous article-traffic slopes,
  coverage, baseline-to-strict comparisons, and sensitivity to the TAQA question pool.
- Milestone: `project_documents/milestone/` (milestone.tex; table and figure from make_tables.py / make_figures.py).

The Dec 10 Wikipedia analysis joined 1,862 of 1,870 questions to November 2026 traffic. Baseline leakage fell by 7.8 to
16.8 points per tenfold increase in traffic in the known TAQA pool, with all three model slopes passing Holm correction.
The 4B and 8B random TAQA samples had near-zero slopes. The Famous estimates were imprecise, and none of the six strict
reduction gradients passed Holm correction. All analyses use existing answers.

Headline (11-24, learning-rate sensitivity, Qwen3-4B, 3 seeds per rate; cells recomputed from summary.json, 0 mismatches):
- SFT + replay is flat across a 10x range (3e-5 / 1e-4 round 3 / 3e-4): famous train-year leak 18.6 / 16.6 / 15.9, held-out
  9.6 / 9.6 / 11.7, TAQA known 42.5 / 39.7 / 40.6; all pass the guardrails. 3e-5 leaks a little more than round 3 (every seed;
  significant on TAQA train years in 2/3). The round-3 SFT rate is not the bottleneck.
- DPO's rate sets a leak vs accuracy trade-off (6e-6 / 2e-5 round 3 / 6e-5): famous train-year leak 20.0 / 14.4 / 9.2 and TAQA
  known 44.5 / 38.1 / 31.4 fall, but famous year-Y accuracy falls too (35.7 / 31.4 / 24.4; base 37.4) and "other" answers rise
  (famous 25 / 36 / 52%). Famous held-out leak does not move (14.2 / 11.7 / 12.8; base 13.8). 6e-5 drops TriviaQA > 2 points in
  1/3 seeds. A higher rate removes leaks by turning answers into wrong ones, not into year-Y answers.

Headline (11-23, final-report experiments; every cell recomputed independently from raw outputs, 0 mismatches):
- GRPO variants (4B, 3 seeds each: no mode separation, graded reward, 2 epochs) all cut leaks vs base and pass the guardrails on
  "contains" and exact match, but none beats round-3 GRPO beyond seed noise. No mode separation and the graded reward lower famous
  train-year leaks a little (lower in 3/3 seeds vs the same GRPO seed, significant in 2/3); on held-out years and TAQA the per-seed
  tests go both ways. The graded reward abstains in 2/3 seeds; 2 epochs fits the training prompts (year-Y answers in training
  ~47 -> ~59%) with no test gain.
- Supplied change year (4B, 8B, 27B): naming the later answer raises leaks a lot; adding its start year cuts them back but not below
  baseline (4B famous: equal; every other model x data: significantly above). The year helps more where the model already dates the
  answer after Y (5 of 6 model x data; exception 27B famous, whose misdates group is small), so missing date knowledge is not the
  main cause, although misdated pairs leak more at baseline.
- Probes: exact change years are often wrong (4B/8B: famous 33-46%, TAQA 7-9% exact), but the after/before-Y judgment agrees across
  the two wordings on 89-94% of known pairs.
- Backend: base runs on HF bf16 match vLLM fp16 (no leak or accuracy difference); 8B DPO fails the guardrail vs the HF reference in 3/3 seeds.
- Exact match: 4B strict / 3-shot / timeline and 27B DPO / timeline pass on "contains" only (the \* in Table 1).
- Ablations (12-10, `results/lookahead_ablation.md`; TA feedback). Strict instruction (4B, 8B, all years): without "As of
  December Y" in the question it has no effect (no lower than baseline; significantly above strict on both datasets); without
  the year in the instruction it keeps part of the effect (below baseline in 3/4, above strict in 4/4); cutoff moved to Y or Y+2:
  TAQA same as strict (4/4), famous up in 2/4 by <= 4 points. So the date in the question does the work; the cutoff is not
  applied literally. SFT + replay (4B, 3 seeds, paired vs round-3 SFT of the same seed): famous-only -> TAQA leaks most of the way
  back to baseline (all seeds, both year groups); TAQA-only -> famous train-year leaks back to baseline (2/3 seeds), TAQA a bit
  higher (train years, 3/3); random TAQA pairs instead of known-only -> TAQA leaks lower (33 vs 39-40, all seeds, both year groups),
  extra removed leaks mostly become "other"; no replay -> guardrail still passes 3/3, leaks barely change (famous held-out back to
  baseline, not significant). All 44 SFT + 24 prompt leak cells match the runs' summary.json.

Headline (11-19): strict halves famous held-out leaks on 4B/8B (only significant famous held-out drop); SFT/DPO cut TAQA known-pair leaks for every 4B/8B seed incl. held-out years (p < 0.001); DPO costs famous accuracy; fixed TAQA leaks rarely become correct (13.4%). GRPO pilot (4B, 3 seeds, lr 5e-5): famous train-year leak 19.4 -> 15.9 (p <= 0.03 every seed), TAQA known leak 49.0 -> 44.7 (significant in 2/3 seeds), keeps accuracy (39.5), recent-date accuracy (43.5) and guardrails; smaller TAQA gain than SFT (39.5) or DPO (37.5).

Earlier finding (Qwen3-4B, TAQA): prompts and LoRA cut leaks a little; the later answer stays reachable under rewording.
