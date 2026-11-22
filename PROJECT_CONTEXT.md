# Project Context
_Last updated: 2026-11-22 02:45_

## What We're Working On
### 11-22: milestone due 11-23; team meets 11-22 to review, then iterate with Claude once or twice
- Main checkout is now on branch `milestone-feedback` (pushed; tracks origin/milestone-feedback):
  77fdfdc (main) -> de5e322 Jae PR #1 (date recall; TA = **Yenna Hwang**) -> 7025dde Jae PR #2 (bullet lists)
  -> 3c8c0a9 ours (TA feedback in milestone, bold red `\ours{}`) -> da19afb ours (results page redesign). Worktree removed.
- Milestone: `report/milestone/milestone.tex`; Jae's edits plain red `\added{}`, ours bold red `\ours{}` (TEMPO + reward
  rationale; `\mathbf{1}` glyph fix; DPO loss inline; "Proposal feedback" sentence; cuts listed in a LaTeX comment).
  Page budget measured on Jae's PDFs (net change <= 0) but NOT compiled: no TeX here (Tectonic download blocked by the
  permission classifier twice). Overleaf upload: top-level `milestone_overleaf.zip` (8 files). Top-level `milestone.pdf`
  (untracked) is Jae's PR #1 build, without our changes; `report/milestone/milestone.pdf` is Jae's PR #2 build.
- Results page: `results/site/overview.html` from `scripts/build_overview.py` (run with `.venv/bin/python`; numbers from
  results/). Starts with "What goes in, what comes out"; labeled HTML bar charts (owner found the scatter hard to read).
- Our F2 change-year probe overlaps Jae's date-recall study (same hypothesis); F2/F3 queue still stopped (see below).
- Gotcha: a branch made with `worktree add -b X origin/Y` tracks Y, so a bare push went to Jae's branch once (restored with
  the owner's OK). Push with an explicit refspec.
- Open: compile (Overleaf, or owner installs TeX) and check 2 pages; PR for milestone-feedback / merge order with Jae's PRs;
  commit the F2/F3 logs and results only after they are verified.

_Last updated: 2026-11-19 21:10_. Owner away until ~11-21; milestone due Nov 23, final report Dec 17.
Topic: explicit temporal leakage ("As of December Y, ..." answered with a later fact). Details in `Project_context/` (start at README).

### GOAL (set 11-19): milestone fully done and ready for the owner's review -- DONE 11-19 21:10 (all items verified)
Check each item before claiming it; a new session should resume from the first unchecked item.
- [x] A. GRPO pilot, lr 5e-5, 3 seeds on Qwen3-4B: queue `scripts/run_grpo.sh` (detached; log `results/logs/run_grpo.log`).
      Done when `results/logs/r3_q4_grpo_site.ok` exists and GRPO rows are in `results/lookahead_round3.md`.
      After seed 0 trains: check `results/lookahead_r3_train_q4_grpo/metrics.jsonl` (KL stays < ~1, no collapse to abstain/other).
      If the queue died: rerun `setsid nohup scripts/run_grpo.sh >> results/logs/run_grpo.log 2>&1 &` (finished steps are skipped).
- [x] B. Milestone has GRPO: `uv run python report/milestone/make_tables.py` (row appears), `make_figures.py` (Fig. 2c),
      one Results sentence at `% GRPO-RESULTS`, remove the `% GRPO-DETAILS` comment; seed 0 at lr 1e-5 is in
      `results/lookahead_grpo_lr1e5_pilot/README.md` (mention only if space allows).
- [x] C. Regenerate `scripts/error_analysis.py` and `scripts/verify_claims.py`; re-check every number in `report/milestone/milestone.tex`
      against `results/` (no invented numbers).
- [x] D. Text still fits 2 pages: `uv run --with pillow python report/milestone/estimate_pages.py report/milestone/milestone.tex` says "fits".
- [x] E. Project_context updated (02 decisions, 06 results, 09 history); nothing committed or pushed without the owner.
Owner to do: confirm the TA name ("Tianyi") and any proposal-feedback items (`% TODO(team)` in milestone.tex); compile on Overleaf
(no TeX locally); review; commit/push.
Result: GRPO 3 seeds done (queue finished 20:55); milestone has the GRPO row, Fig. 2c and a Results sentence; error analysis now uses
the same train/test exclusion as the report (64/64 runs consistent); every number re-checked; estimate fits by ~1 line (14pt).
### PHASE 2 (set 11-19 21:10; for the final report; GPU only when idle; milestone not changed; no commits)
- [x] F1. (done 02:13 11-20: 45/45 runs + 3 summaries, no FAILED) Strict prompt + trained adapters (q4 sft/dpo/grpo, q8 sft/dpo; 3 seeds; famous, TAQA, guardrails): queue
      `scripts/run_followups.sh` (configs `scripts/make_followup_configs.py` -> `configs/lookahead/followup/`; log
      `results/logs/run_followups.log`; started 21:07, ~5-6 h). Done when the log says FOLLOWUP1_DONE with no FAILED.
      If it died: `setsid nohup scripts/run_followups.sh >> results/logs/run_followups.log 2>&1 < /dev/null &` (finished steps skipped).
- [ ] F2. Change-year probe (hypothesis: models follow the date only when they know when the answer changed) and
- [ ] F3. reworded-date robustness: code by a subagent (offline tests), queue `scripts/run_followups2.sh` (waits for F1);
      reviewed and launched 21:27 (log `results/logs/run_followups2.log`; ~4 h GPU after F1). Report: `scripts/followup_report.py` -> `results/lookahead_followups.md`.
      STATUS 11-22 01:15: queue DIED 11-20 05:29 mid `fu_q4_dpo_suffix_famous` (machine restarted 06:33; no FAILED line).
      Done: smokes, change-year q4+q8, all base runs, all indec + dateis adapter runs, q4_sft suffix. Left: 8 suffix runs
      (q4 dpo/grpo, q8 sft/dpo x famous/taqa, ~1 h GPU) + fu2_summaries. Resume (owner OK first):
      `setsid nohup scripts/run_followups2.sh >> results/logs/run_followups2.log 2>&1 < /dev/null &`. followups.md (11-20 01:49) has F1 only.
- [ ] F4. Verify every number in `results/lookahead_followups.md` against raw outputs; Project_context 06/09 updated; README results
      updated and pushed (owner asked 11-20 02:05 to push and keep the README results current); summary for owner.
      Pushed 77fdfdc (11-20 02:12). Milestone PDF not built (no TeX): owner compiles on Overleaf or approves a local TeX install.

## Project Overview
COMS 4705 team project; proposal handed in Nov 11; milestone Nov 23; final Dec 17. See `Project_context/01_overview.md`.

## Key Paths & Files
See `Project_context/README.md` (repo map) and `Project_context/07_infrastructure.md` (how to run).

## Architecture & Decisions
See `Project_context/02_decisions.md`. Owner rule: no backwards compatibility; delete killed work, log one line.

## Session History
See `Project_context/09_history.md`.
