# Project Context
_Last updated: 2026-12-16 (report and code submitted)_

## What We're Working On
- 12-16 11:37 PM: SUBMITTED on Gradescope. Report PDF (Overleaf v140+, 10 pages, main text ends p8) and code ZIP,
  both with Jae Park and Nabeil Kizilbash in the group (Nabeil's Gradescope email is nabeil.kizilbash@columbia.edu).
- 12-16: code ZIP (Ed #433: not graded, kept for honor-code checks; include README + requirements.txt). Gradescope code
  upload cap: 256 files, 100 MB. Plan: fresh GitHub clone + .git, leave out results/ and configs/ (README: `git checkout -- .`),
  about 93 MB / 173 files. README rewritten for reproduction (no-GPU steps verified on a fresh clone); requirements.txt from uv.lock.
  12-16: repo made public at the owner's request (gh repo edit), after being told history has Jae's email and our notes.
- 12-16: teammates edit in Overleaf directly; pull their edits into the repo before any upload (an upload would overwrite them).
  Due 12-17 11:59 PM on Gradescope: Final Project Report (PDF) and Final Project Code (ZIP); tag teammates. Nabeil line still blank.
### 12-14: final report (due Dec 17) on Overleaf, shared with the team
- Overleaf project "COMS4705 Final Project Report" (6b208c2e0e24f506d7042b17), owner's account; Jae (jp4920@columbia.edu) and
  Nabeil (nk3309@columbia.edu) invited as editors (pending). Compiles with 0 errors/warnings: main text ends top of page 8,
  Team contributions + references on pages 9-10. The 2 unused appendix files were deleted in Overleaf
  (owner's yes); Overleaf and GitHub hold the same files. The owner's Overleaf login is in the "EDUARDO-DESKTOP" Chrome.
- Course template (Overleaf 6b1b5855bdc070e3f0983ac8, "COMS4705: Final Project Template (F2026)"): 6-8 pages excluding
  references, title/abstract/figures/tables count, strict (nothing graded past page 8), NO appendix, no page break after the
  abstract; sections Introduction, Related Works, body (you decide: approach, experiments, analysis), Conclusion; then
  \newpage + "Team contributions" paragraph (not counted) before references. Submit PDF + code zip (<=1MB) on Gradescope,
  tag all members. Reports are posted on the course site unless we opt out on Ed.
- `project_documents/final/final_report.tex` follows it (subtitle "Columbia COMS 4705 Final Project"); floats sit in the text;
  milestone date-recall table dropped (no appendix). Team contributions is a red-marked draft: Nabeil's sentence is a
  placeholder, each member should edit theirs. GitHub copy = Overleaf copy as of 12-14; copy later Overleaf edits back.
- 12-14 later: owner asked for milestone-style wording (plain, few numbers in paragraphs; numbers stay in tables) and
  sections on new pages when possible. Done: \newpage before Experiments, Ablations, Analysis, Limitations (not Intro:
  template forbids a break after the abstract; Related Works/Approach would push past 8 pages); all floats [!htb] so the
  headings sit at page tops. Main text ends page 8 (~40% down); 10 pages total. final_report.pdf in the repo = this build.
- 12-14 (evening): Codex CLI (WSL, ~/.nvm/versions/node/v22.17.0/bin/codex, `codex exec -s read-only -i page*.png`)
  reviewed the PDF for visual clarity only; all 10 fixes applied. Figure 1 now drawn at page width by
  make_final_assets.py via milestone make_figures.leak_rates(out, size, font, final=True) (defaults still give the
  identical milestone figure). final/table.tex is now GENERATED from milestone/table.tex (shorter method names, arrows
  under headers, \rlap superscripts). Generated superscripts use sup() -> \rlap so numbers stay aligned. Floats:
  training table is Table 1 (page 3), main table is Table 2 (page 4); \newpage before 4.1 and before the SFT ablation
  paragraph. NeurIPS style sets abovecaptionskip=0 for tables, so below-table captions need an explicit \vspace.
  Red draft banner removed; Nabeil's contribution is still a red [to fill in] (no info in git history).
  Gotcha: parallel Edit-tool calls on one WSL file collide (EPERM rename); edit serially or via WSL python.
  Second Codex pass (8/10 fixed, 2 partly): then Figure 1 final mode uses a degree sign for 'not significant' (tables use
  * for loose matching) and moves value labels off the dashed baseline; Tables 5-6 get \addlinespace between models;
  contributors on separate lines; PEFT bib URL is \href+\texttt with one \allowbreak. Skipped by choice: page 8 gap
  (owner wants sections on new pages) and shared x-scales in Figure 1.
  Owner dislikes slogan phrasing (e.g. "X is a cue, not a constraint", "X does the work"); headings and claims are
  now plain descriptions. Keep it that way.
- `make_final_assets.py` writes tables/{ablation_strict,ablation_sft,supplied_year,wiki}.tex (each ends with \bottomrule:
  \bottomrule right after \input gives "Misplaced \noalign") and figures/ablation_strict.pdf from the results .md files.
- TA meeting notes (Dec 10): no problems expected; explain what is going on under the hood (Analysis section); temporal
  ablation most impactful (= our strict-instruction ablation), Wikipedia ablation for extra credit (Jae's, done); no further
  work; Qwen4 35B only as future work.

### 12-10: Jae's Wikipedia traffic analysis merged (PRs #3, #4; extra work the TA asked for)
- #3 `experiments/wikipedia_pageviews/`: question-to-article mapping (19,654 rows), pageview collector, methodology README.
- #4 `scripts/wikipedia_popularity_report.py` -> `results/wikipedia_popularity/` (report.md, slopes CSVs, summary.json) from the
  frozen snapshot `experiments/wikipedia_popularity/question_pageviews.csv` (Nov 2026 views); guide section added by Jae in
  build_guide.py. Finding: within baseline-known TAQA, more-viewed articles leak less (all 3 models, Holm-significant);
  Famous and strict-reduction slopes not significant. Association with recent attention, not historical popularity.
- Checked before merging: trial merge reproduced every number within 1e-9 (report.md byte-identical); guide rebuild differs only
  in its commit stamp. Merged with merge commits 9c3e356 (#3) and a321d5a (#4); both branches deleted afterwards (owner's yes).
- claude.ai artifact NOT yet republished with Jae's section (public page; owner to decide).

### 12-09/10: ablations of the two best methods DONE (TA feedback; meeting Thu Dec 10, office hours 3-5 PM)
- Queue finished 05:17, 72 runs + summaries + report, no FAILED. Findings in `Project_context/06_results.md` (Ablations bullet);
  table `results/lookahead_ablation.md`. Guide section "Ablations" has takeaways (asserted against the report) and an intro
  bullet. Artifact republished; repo HTML pushed. Owner emailed themself the repo link for work.
- Next: TA meeting; final report (due Dec 17) once instructions are posted.
- TA (Yenna) asked for ablations: remove pipeline parts, vary the cutoff / query date. Owner chose the best prompting method
  (strict instruction) and the best fine-tuning method (SFT + replay).
- Strict variants (`lookahead.STRICT_VARIANTS`, `strict_variant_prompt`; wired into measure/guardrail scripts): strict_nodate
  (no "As of December Y" in the question), strict_noyear ("Use only information available at that date."), strict_early /
  strict_late (cutoff Jan 1 of Y / Y+2). 4B and 8B, famous + TAQA + guardrails, vLLM; all years reported (nothing trained).
- SFT variants (4B, 3 seeds, else = round 3): noreplay (n_replay 0), random (1,226 random TAQA train pairs, seed 0, from the
  28,122 candidates, 49 overlap known-only; + the 567 famous), famousonly (567), taqaonly (1,226). Pair files
  data/lookahead/trainpairs_q4_{random,famousonly,taqaonly}.json.
- `scripts/make_ablation_configs.py` -> `configs/lookahead/abl/` (72 configs, copies of r3 with one change, asserted); queue
  `scripts/run_ablation.sh` (launched 12-09 23:38, log results/logs/run_ablation.log, ~7 h; prompts first, then SFT seed 0 of
  every variant, then seeds 1-2); report `scripts/ablation_report.py` -> `results/lookahead_ablation.md`.
- Guide: last Results subsection "Ablations" (`ablation_html` in build_guide.py, parses lookahead_ablation.md; takeaways
  computed from its paired tests with asserts).
- Repo perturbedmuffin/coms4705-lookahead-bias is PRIVATE; the guide HTML is self-contained (works offline) at
  project_documents/project_guide.html. GitHub Pages would make it public: only with the owner's OK.
- Gotchas: `python3` in Git Bash is Windows Python 3.7 (cp1252, CRLF on write): edit files in WSL or with Edit/Write only.
  Never put backticks in an unquoted heredoc inside `bash -lc` (they execute; one re-ran run_ablation.sh briefly, no harm).

### 12-07: project guide for the TA meeting (owner: "Do not start drafting the final report")
- `project_documents/project_guide.html` = intro (status + project in one minute), Methodology (task, data and models, methods, scoring),
  Results (main charts + significance table, goal table, removed-leak bars, supplied change year). Trimmed 12-07 (owner: too much); the fuller version (claims, follow-ups, GRPO/LR/backend/exact checks, limitations, TA questions, glossary) is in git at cfeb28a.
- Built by `uv run python scripts/build_guide.py` (reuses `scripts/build_overview.py` charts/CSS; no hand-typed numbers; asserts
  check each prose claim against `results/*.md`). Rebuild after any results change. Checked in Chrome at desktop width.
- claude.ai copy (shared publicly by link; republish with shared_live "public", artifact_title "Look-Ahead Project Guide"): https://claude.ai/artifact/HinQg1a5fytGo5LBwNnLqC. Republish after rebuilding.
- Next: TA meeting; final report (due Dec 17) once instructions are posted. LR results committed with the guide.

### 11-24: learning-rate sensitivity DONE (owner: "continue with the experiments until 10am")
- Queue `scripts/run_lr.sh` 02:29-08:09, 48 runs + summaries, no FAILED (configs `scripts/make_lr_configs.py` -> `configs/lookahead/lr/`).
  Qwen3-4B SFT + replay at lr 3e-5 / 3e-4 (round 3: 1e-4) and DPO at 6e-6 / 6e-5 (round 3: 2e-5), 3 seeds each, evaluated like
  round 3. Logged peak lr matches the config. Sensitivity check, not model selection (round-3 rates stay the headline).
- Table: `uv run python scripts/lr_report.py` -> `results/lookahead_lr.md` (reuses final_report/followup_report helpers).
  Checked: round-3 rows equal lookahead_round3.md; all 32 LR cells recomputed from each run's summary.json, 0 mismatches.
- Findings in `Project_context/06_results.md` (SFT flat across 10x; DPO lr trades leaks for accuracy). Committed 12-07.
- Note: one manual line in results/COMMANDS.log (02:29, the launch command) differs in format from the automatic entries.

### 11-23: final-report experiments DONE (milestone submitted 11-23; final report due Dec 17, 11:59 PM)
- Queues `scripts/run_final.sh` (03:01-15:03) then `scripts/run_final2.sh` (27B change-year probes + report; 15:04-15:12); no FAILED.
  Covers the milestone's Future Work: GRPO study (no mode separation, graded reward, 2 epochs; 3 seeds each), supplied change
  year (start-year note vs name-only note, 4B/8B/27B), a second change-year probe wording, HF bf16 base runs (backend control).
- Tables: `uv run python scripts/final_report.py` -> `results/lookahead_final.md` (also exact-match guardrails). Verified: all
  1058 cells recomputed independently from raw outputs, 0 mismatches. Findings: `Project_context/06_results.md`.
- Final-report instructions: not posted as of 11-23 afternoon (course site lists "Final Project Report assigned" Nov 23, no link;
  nothing on Ed).
- Next: draft the final report once its instructions are posted.

### 11-22 evening: repo cleanup, one branch
- Implicit hindsight dropped (owner, 11-22). Milestone text: plain language, fewer numbers; Figure 1 = bars (make_figures.py).
- **Branch rule (owner, 11-22): `main` only, zero other branches.** Teammates' branches get merged into main right away, after questions are answered.
  Old local branches kept only as tags: `archive/local-main-2026-11-22`, `archive/lookahead-2026-11-22`.
- Deliverables live in `project_documents/` (proposal/, milestone/: PDF, LaTeX, figures, generators; README lists versions).
  `report/` is gone. Overleaf "COMS4705 Project Milestone" is the working copy; copy edited .tex back into `project_documents/milestone/`.
- Milestone v2 (11-22): TA feedback, "Question, input and output" paragraph (Nabeil's comment + professor's input/output ask), red removed.
- Removed from git: run logs (`results/logs/`, now ignored), old phase 2-4 runs (steering vector, as-of token, early LoRA: results
  lookahead_{f,g,p,r,t,val,go,m1,m2,m2v2,m3}_*, their configs and scripts). All in git history.
- F2/F3 done and verified 11-22 (F4): 72 follow-up runs recompute exactly from outputs; sampled McNemar cells, change-year accuracy and
  the knows_after split match `results/lookahead_followups.md`. Committed. Findings: "In December Y" and suffix wordings RAISE leaks
  (indec 16/21, suffix 14/21 significant rises); "The date is December 31, Y." lowers them (11/21). Strict on DPO (4B, 8B) and 8B SFT
  fails the TriviaQA guardrail. TAQA leaks are far lower when the model dates the leaked answer after Y (4B 32 vs 59%).

### 11-22: milestone due 11-23; team meets 11-22 to review, then iterate with Claude once or twice
- Main checkout is now on branch `milestone-feedback` (pushed; tracks origin/milestone-feedback):
  77fdfdc (main) -> de5e322 Jae PR #1 (date recall; TA = **Yenna Hwang**) -> 7025dde Jae PR #2 (bullet lists)
  -> 3c8c0a9 ours (TA feedback in milestone, bold red `\ours{}`) -> da19afb ours (results page redesign). Worktree removed.
- Milestone: `project_documents/milestone/milestone.tex`; Jae's edits plain red `\added{}`, ours bold red `\ours{}` (TEMPO + reward
  rationale; `\mathbf{1}` glyph fix; DPO loss inline; "Proposal feedback" sentence; cuts listed in a LaTeX comment).
  Page budget measured on Jae's PDFs (net change <= 0) but NOT compiled: no TeX here (Tectonic download blocked by the
  permission classifier twice). Overleaf upload: top-level `milestone_overleaf.zip` (8 files). Top-level `milestone.pdf`
  (untracked) is Jae's PR #1 build, without our changes; `project_documents/milestone/milestone.pdf` is Jae's PR #2 build.
- Results page: `results/site/overview.html` from `scripts/build_overview.py` (run with `.venv/bin/python`; numbers from
  results/). Starts with "What goes in, what comes out". 11-22 (owner asked): method charts are LINE charts over the asked
  year Y (per_year in summary.json; prompting / fine-tuning panels, baseline dashed gray, held-out 2015/2020 shaded, legend =
  all-years rate, per-year table in <details>); date recall = slope chart; fixed-leak breakdown stays a stacked bar (owner
  chose). SVG drawn by inline JS from embedded SPECS. Copied to Desktop\COMS4705 Milestone\results_overview.html. NOT committed.
  Screenshot check: node + gstack's playwright (python playwright's bundled node lacks libatomic).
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
- [x] B. Milestone has GRPO: `uv run python project_documents/milestone/make_tables.py` (row appears), `make_figures.py` (Fig. 2c),
      one Results sentence at `% GRPO-RESULTS`, remove the `% GRPO-DETAILS` comment; seed 0 at lr 1e-5 is in
      `results/lookahead_grpo_lr1e5_pilot/README.md` (mention only if space allows).
- [x] C. Regenerate `scripts/error_analysis.py` and `scripts/verify_claims.py`; re-check every number in `project_documents/milestone/milestone.tex`
      against `results/` (no invented numbers).
- [x] D. Text still fits 2 pages: `uv run --with pillow python project_documents/milestone/estimate_pages.py project_documents/milestone/milestone.tex` says "fits".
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
      RESUMED 11-22 17:12 with owner OK; FOLLOWUP2_DONE 18:18, no FAILED. followups.md regenerated (all 3 sections).
      Results page: new section "After the milestone: three follow-ups" (dot charts: strict+adapters, change-year split,
      reworded dates; numbers from summary.json + followups.md, claims computed in followups_html()). Copied to Desktop.
      VERIFIED 11-22 18:30: independent recompute of every cell of followups.md from raw outputs, 0 mismatches.
      Open from the check: (a) base/prompting runs = vLLM fp16, adapter runs = HF bf16 (confirmed in configs) -> base-vs-adapter
      gaps include a backend change; milestone.tex line 133 says "4B/8B run in bf16" (inaccurate for base runs). Fix = 1 line,
      or measure with an HF bf16 base run (~30 min GPU). Owner to decide. (b) followups.md guardrail TriviaQA p-values use 980
      deduped questions vs rates on 1000 (no verdict flips); (c) "± std" is population std (ddof=0), unlabeled.
      11-22: browser access. Claude in Chrome is unsupported from WSL (code.claude.com/docs/en/chrome.md). Owner may move to a
      desktop-app Code tab session on the WSL distro (this folder) and use its Browser pane (Ctrl+Shift+B) to work in Overleaf.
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
