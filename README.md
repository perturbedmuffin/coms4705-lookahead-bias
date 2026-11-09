# Look-ahead bias: reducing explicit temporal leakage in language models

Asked "As of December 2014, who is ...?", language models often answer with facts that only became true later. This repo
measures that explicit temporal leakage and tests methods that reduce it while keeping general knowledge.

**Start at `Project_context/README.md`**: overview, decisions, data, methods, evaluation, results, infrastructure, open problems.

Layout: `src/defaults/` library code, `scripts/` entry points, `configs/lookahead/` one YAML per run, `data/lookahead/` built
datasets, `results/<run_id>/` config, command and outputs per run, `tests/`. Use `uv run`.
