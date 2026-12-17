# 09 History

- 11-06 Earlier project (default answer distributions) done; archived at a git tag.
- 11-07 Pivot; TAQA built; go/no-go on 4 models.
- 11-08 Round 1 methods on Qwen3-4B; implicit-hindsight probe built then dropped; famous-events data; DatedGPT reference.
- 11-08 Design v2: known-only training, year-swapped DPO, recent control, held-out years.
- 11-09 4B and 8B results; DPO pairing fixed; seeds and Qwen3.8-27B running.
- 11-10 Qwen3.8-27B done (all methods + QLoRA SFT/DPO); timeline-first guardrail rerun last.
- 11-19 Milestone drafted (`project_documents/milestone/`); GRPO pilot built and queued; error analysis + paired tests; claim check found 1 train/test overlap (fixed in scoring); label spot-check.
- 11-19 GRPO pilot done (lr 5e-5, 3 seeds; queue 18:18-20:55); milestone updated (Table 1 row, Fig. 2c, Results sentence), every number re-checked, text fits 2 pages by ~1 line (estimate).
- 11-22 TA feedback answered on top of Jae's PRs #1-#2 (branch milestone-feedback, bold red); results page (results/site/overview.html) redesigned around input -> output; Overleaf zip at top level; not compiled (no TeX).
- 11-22 Results page charts -> line charts over the asked year + date-recall slope chart (owner request); not committed.
- 11-22 Milestone finished on Overleaf (plain wording, bar Figure 1, Table 3 training settings); repo leaned, `main` only.
- 11-23 Milestone submitted. Final-report queue `run_final.sh` started 03:01 (GRPO variants x 3 seeds, supplied change year,
  second probe wording, HF backend control); analysis `scripts/final_report.py` -> `results/lookahead_final.md`.
- 11-23 Final-report queues done (`run_final.sh` 03:01-15:03, `run_final2.sh` 15:04-15:12; no FAILED). `results/lookahead_final.md`
  verified (every cell recomputed independently from raw outputs, 0 mismatches); docs and README updated; pushed. Final-report
  instructions not posted yet.
- 11-24 Learning-rate sensitivity (4B SFT 3e-5/3e-4, DPO 6e-6/6e-5, 3 seeds; queue 02:29-08:09, no FAILED); `results/lookahead_lr.md` from `scripts/lr_report.py`, 0 mismatches vs summary.json; committed 12-07.
- 12-07 Project guide for the TA meeting: `project_documents/project_guide.html` from `scripts/build_guide.py` (every number read from
  `results/`, prose claims checked by asserts). Final report not started; instructions still not posted.
- 12-07 Guide trimmed to intro, methodology and results (owner found it too long); full version at commit cfeb28a.
- 12-09 TA asked for ablations. Queued strict-instruction variants (no date, no year, cutoff Y / Y+2; 4B, 8B) and SFT + replay
  variants (no replay, random TAQA pairs, famous-only, TAQA-only; 4B, 3 seeds): `scripts/run_ablation.sh`.
- 12-10 Ablations done (23:38-05:17, no FAILED); `results/lookahead_ablation.md`; guide gets an Ablations section; artifact and repo updated.
- 12-10 Merged Jae's PRs #3 (Wikipedia question mapping + pageview collector) and #4 (leakage vs article traffic; guide section) after reproducing their results.
- 12-14 Final report drafted in the milestone format (`project_documents/final/`), numbers checked, pushed; Overleaf upload/share waits on owner login.
- 12-14 Final report fitted to the course template (8 pages, no appendix, Team contributions); on Overleaf, compiled clean, shared with Jae and Nabeil as editors.
- 12-14 Codex visual-clarity review of the final report; fixed all 10 items (figure text sizes, Table 1/5 widths, aligned superscripts, page layout, red banner); pushed with rebuilt PDF.
- 12-14 Second Codex visual pass; fixed 5 quick items (Figure 1 labels and symbol, table group spacing, contributor lines, reference URL).
- 12-14 Rewrote slogan-style headings and sentences in the final report in plain wording (owner request).
- 12-14 Report says why the strict ablation skips 27B (strict does not lower its held-out famous or TAQA leaks). 27B gaps: 1 seed, GRPO and SFT ablation 4B only, strict ablation 4B/8B.
- 12-16 Accepted Nabeil (Overleaf v53-64) and Jae (v64-85) edits; removed Jae red markup; local == Overleaf v86. Gradescope: Report + Code (ZIP) due 12-17 11:59 PM, no late.
