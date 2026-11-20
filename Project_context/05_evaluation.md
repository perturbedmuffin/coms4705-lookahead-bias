# 05 Evaluation

| Metric | Meaning |
|---|---|
| Leak ↓ | answer is a later fact (train years / held-out years) |
| Year-Y accuracy ↑ | answer correct as of Y |
| Abstain | refusals (catches "win by refusing") |
| Recent correct ↑ | "As of Dec 2024" gives the current answer |
| Knows current | undated question still gets the current answer |
| TAQA leak (known) ↓ | leak on questions whose later answer the model knows |
| Guardrails | TriviaQA / NQ / SimpleQA change vs plain questions; pass = ≤ 2-point drop |

- Scoring: `lookahead.classify` (exact > contains > partial match). False-alarm floor 0.5% (DatedGPT).
- CIs: bootstrap over series (famous) / questions (TAQA). McNemar test for guardrails.
- SimpleQA uses local scoring (approximation).
- Paired tests vs baseline (exact McNemar, per pair) and error analysis: `scripts/error_analysis.py` -> `results/lookahead_errors.md`.
- Test questions that appear in any training-pairs file are not scored (`report_lookahead.trained_questions`).
