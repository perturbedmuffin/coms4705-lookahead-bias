# Project_context: start here

Everything a new reader (human or agent) needs to understand, review or continue this project. Kept current; history is
compressed into `09_history.md`. Dropped work is deleted from the repo and recorded in one line in `02_decisions.md`.

**Project in one sentence.** Language models asked about the past ("As of December 2014, who is the US President?")
often answer with facts that only became true later; we measure this explicit temporal leakage and test methods that
reduce it without hurting general knowledge.

## Reading order
| File | What it holds |
|---|---|
| `01_overview.md` | Research question, scope, current status, team constraints |
| `02_decisions.md` | Every decision that shaped the project, with the reason (newest first) |
| `03_data.md` | Datasets, how they are built and split, licenses |
| `04_methods.md` | Every leak-reduction method: recipe, code, models it runs on |
| `05_evaluation.md` | Metrics, scoring rules, guardrails, statistics |
| `06_results.md` | Current results and where each number comes from |
| `07_infrastructure.md` | Machine, environment, model serving quirks, how to run and reproduce |
| `08_open_problems.md` | Known weaknesses, open questions, next steps |
| `09_history.md` | Compressed timeline of what was done |
| `10_proposal_mapping.md` | COMS 4705 proposal template requirements mapped to this project (papers, compute, baselines) |
| `course/` | The course's proposal template PDF (local only, git-ignored) |
| `research/` | Agent research notes: explicit-leak methods, model scouting, famous-events dataset build |

## Where things are in the repo
| Path | Purpose |
|---|---|
| `src/defaults/` | Library code (the folder name is historical): `lookahead.py` (records, prompts, answer classifier), `lm.py` (model loading, chat prompts, vLLM and HF generation), `interventions.py` (steering, learned tokens, answer log-probs), `common.py` (run bookkeeping) |
| `scripts/` | Entry points: data builders, measurement, training, guardrails, reports, queues |
| `configs/lookahead/` | One YAML per run; `r3/` is the current model x method grid, `dated/` the DatedGPT reference |
| `data/lookahead/` | Built datasets (committed); raw downloads live in `data/external/` (git-ignored) |
| `results/<run_id>/` | Per run: `config.yaml`, `meta.json` (command, commit, timing), outputs, `summary.json` |
| `results/COMMANDS.log` | Every logged command, one per line |
| `results/lookahead_round3.md` | Current main results table (generated) |
| `tests/` | Unit tests for the record builder and answer classifier (`uv run pytest`) |

## Rules this project follows
- Never invent a number: every reported number comes from a logged run under `results/`.
- One seed so far; say so wherever results are reported.
- Look forward only: when a decision kills earlier work, delete it and add one line to `02_decisions.md`.
- Use `uv run` (Python 3.11 venv in `.venv`). Do not change the environment while GPU jobs run.
