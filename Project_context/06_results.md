# 06 Results

Source of truth (generated, never edit by hand):
- `results/lookahead_round3.md`: every model × method, with CIs and seed spread.
- `results/site/index.html`: one-page summary.
- `results/lookahead_dated.md`: DatedGPT reference.
- `results/lookahead_errors.md`: paired McNemar tests, leak anatomy (year gap, series type, cutoff year), what replaces fixed leaks.
- `results/lookahead_claims.md` (`scripts/verify_claims.py`): proposal claims recomputed from data; `results/lookahead_label_check.md`.
- Milestone: `project_documents/milestone/` (milestone.tex; table and figure from make_tables.py / make_figures.py).

Headline (11-19): strict halves famous held-out leaks on 4B/8B (only significant famous held-out drop); SFT/DPO cut TAQA known-pair leaks for every 4B/8B seed incl. held-out years (p < 0.001); DPO costs famous accuracy; fixed TAQA leaks rarely become correct (13.4%). GRPO pilot (4B, 3 seeds, lr 5e-5): famous train-year leak 19.4 -> 15.9 (p <= 0.03 every seed), TAQA known leak 49.0 -> 44.7 (significant in 2/3 seeds), keeps accuracy (39.5), recent-date accuracy (43.5) and guardrails; smaller TAQA gain than SFT (39.5) or DPO (37.5).

Earlier finding (Qwen3-4B, TAQA): prompts and LoRA cut leaks a little; the later answer stays reachable under rewording.
