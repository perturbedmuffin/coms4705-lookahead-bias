# 06 Results

Source of truth (generated, never edit by hand):
- `results/lookahead_round3.md`: every model × method, with CIs and seed spread.
- `results/site/index.html`: one-page summary.
- `results/lookahead_dated.md`: DatedGPT reference.
- `results/lookahead_errors.md`: paired McNemar tests, leak anatomy (year gap, series type, cutoff year), what replaces fixed leaks.
- `results/lookahead_claims.md` (`scripts/verify_claims.py`): proposal claims recomputed from data; `results/lookahead_label_check.md`.
- `results/lookahead_followups.md` (`scripts/followup_report.py`): strict prompt on adapters, change-year probe, reworded dates.
- `results/lookahead_final.md` (`scripts/final_report.py`): GRPO variants, supplied change year, two probe wordings, backend control, exact-match guardrails.
- Milestone: `project_documents/milestone/` (milestone.tex; table and figure from make_tables.py / make_figures.py).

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

Headline (11-19): strict halves famous held-out leaks on 4B/8B (only significant famous held-out drop); SFT/DPO cut TAQA known-pair leaks for every 4B/8B seed incl. held-out years (p < 0.001); DPO costs famous accuracy; fixed TAQA leaks rarely become correct (13.4%). GRPO pilot (4B, 3 seeds, lr 5e-5): famous train-year leak 19.4 -> 15.9 (p <= 0.03 every seed), TAQA known leak 49.0 -> 44.7 (significant in 2/3 seeds), keeps accuracy (39.5), recent-date accuracy (43.5) and guardrails; smaller TAQA gain than SFT (39.5) or DPO (37.5).

Earlier finding (Qwen3-4B, TAQA): prompts and LoRA cut leaks a little; the later answer stays reachable under rewording.
