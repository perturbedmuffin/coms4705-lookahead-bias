# Look-ahead bias in language models

COMS 4705 final project, Columbia University, Fall 2026. Team: Eduardo Barrera, Jaehyung Park and Nabeil Kizilbash.
TA mentor: Yenna Hwang.

GitHub: https://github.com/perturbedmuffin/coms4705-lookahead-bias

Ask a language model "As of December 2014, who was ...?" and it often gives an answer that only became true later. We call
that a leak. This project measures leaks in Qwen3 models (4B, 8B and 27B) and tests prompting and fine-tuning methods that
reduce them without hurting general knowledge. The final report (PDF) is submitted separately on Gradescope.

## If you have the Gradescope zip

Gradescope accepts at most 256 files and 100 MB, so the zip leaves out the `results/` and `configs/` folders (about 2,000
small files). They are still in the git history in `.git`. To bring them back, run this inside the unzipped folder:

```sh
git checkout -- .
```

After that the folder matches the GitHub repository, history included.

## Check the report's numbers (no GPU)

Every model answer we used is saved in `results/`, so the tables and figures can be rebuilt on a laptop without running a
model. This takes about 5 minutes and only needs [uv](https://docs.astral.sh/uv/); it does not install the GPU packages.

1. Download the TAQA dataset (Apache-2.0) once. It is not stored in git.

   ```sh
   uv run --no-project --with huggingface_hub hf download ROIM/temporal-alignment-qa --repo-type dataset --local-dir data/external/taqa
   ```

2. Rebuild the result files, tables and figures:

   ```sh
   py() { uv run --no-project --python 3.11 --with matplotlib --with pyyaml python "$@"; }
   py scripts/round3_report.py
   py scripts/error_analysis.py
   py scripts/ablation_report.py
   py scripts/final_report.py
   py scripts/wikipedia_popularity_report.py
   py project_documents/milestone/make_tables.py
   py project_documents/final/make_final_assets.py
   ```

3. Run `git status`. The only changes should be new creation dates inside the PDF figures and rounding in the last digit of
   the numbers in `results/wikipedia_popularity/`.

## Where each part of the report comes from

| In the report | Result file | Made by |
|---|---|---|
| Main comparison (table and Figure 1) | `results/lookahead_round3.md` | `scripts/round3_report.py`, `project_documents/milestone/make_tables.py` and `make_figures.py` |
| Paired tests and error analysis | `results/lookahead_errors.md` | `scripts/error_analysis.py` |
| Strict-instruction and SFT + replay ablations (Figure 2) | `results/lookahead_ablation.md` | `scripts/ablation_report.py` |
| Supplied change year and GRPO variants | `results/lookahead_final.md` | `scripts/final_report.py` |
| Wikipedia traffic | `results/wikipedia_popularity/report.md` | `scripts/wikipedia_popularity_report.py` |
| Follow-ups and learning-rate check | `results/lookahead_followups.md`, `results/lookahead_lr.md` | `scripts/followup_report.py`, `scripts/lr_report.py` |
| DatedGPT reference | `results/lookahead_dated.md` | `scripts/dated_report.py` |
| Date-recall experiment | `results/date_recall/` | see `experiments/date_recall/README.md` |

The report's tables are in `project_documents/final/tables/` and its figures in `project_documents/final/figures/`.
`results/lookahead_claims.md` (from `scripts/verify_claims.py`) checks the main claims against the result files.

## Re-run the experiments (GPU)

We ran everything on one RTX 3090 Ti (24 GB) under WSL2 with Python 3.11. Install the full environment with:

```sh
uv sync
uv run pytest
```

`requirements.txt` lists the same pinned packages for `pip install -r requirements.txt`.

Each run is one YAML file in `configs/lookahead/` and writes its outputs to `results/<run_id>/`. `results/COMMANDS.log` lists
every command we ran, in order. Models download from Hugging Face on first use. Besides TAQA (above), the runs need the
TriviaQA, NQ-Open and SimpleQA guardrail sets in `data/external/guardrail/`; the file names are in
`scripts/guardrail_lookahead.py`.

The queue scripts re-run the experiments, roughly in the order we ran them. Each one skips steps that already finished. Create
the log folder first with `mkdir -p results/logs`.

| Order | Command | What it runs |
|---|---|---|
| 1 | `scripts/run_round4.sh q4 q8` | Qwen3-4B and 8B: baseline, prompting methods, SFT + replay and DPO, guardrails |
| 2 | `scripts/run_seeds.sh q4 q8` | the second and third training seeds |
| 3 | `scripts/run_q38.sh` | Qwen3.8-27B (4-bit) |
| 4 | `scripts/run_grpo.sh` | the GRPO pilot on 4B |
| 5 | `scripts/run_followups.sh`, then `scripts/run_followups2.sh` | strict prompt on trained models, change-year probe, reworded dates |
| 6 | `scripts/run_final.sh`, then `scripts/run_final2.sh` | supplied change year, GRPO variants |
| 7 | `scripts/run_lr.sh`, `scripts/run_dated.sh` | learning-rate check, DatedGPT reference |
| 8 | `scripts/run_ablation.sh` | the ablations |

## Layout

- `src/defaults/`: shared code (prompts, scoring, model loading)
- `scripts/`: entry points, run queues and report scripts
- `configs/lookahead/`: one YAML per run
- `data/lookahead/`: the built datasets (questions, splits, training pairs)
- `results/`: saved outputs for each run, plus the summary files above
- `experiments/`: the date-recall and Wikipedia experiments, each with its own README
- `project_documents/`: proposal, milestone, and the scripts that make the final report's tables and figures
- `tests/`: tests (`uv run pytest`)
- `Project_context/`, `PROJECT_CONTEXT.md`, `docs/`: our working notes
