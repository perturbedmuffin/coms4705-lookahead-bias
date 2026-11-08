# Look-ahead bias: explicit leakage vs implicit hindsight

Do cheap interventions (prompt, steering vector, learned `<as-of-Y>` token, LoRA) remove hindsight from an LM, or only hide explicit leaks?
Run log: `RESULTS_lookahead.md`. Page: `results/site/index.html` (built by `scripts/build_site.py`). Versions: `ENV.md`.
The earlier default-distributions project is at git tag `default-distributions-v1`.

Layout: `src/defaults/` library code, `data/lookahead/` built TAQA splits, `configs/lookahead/` one YAML per run,
`scripts/` entry points, `results/<run_id>/` config, command and output per run, `tests/` tests. Use `uv run`.
