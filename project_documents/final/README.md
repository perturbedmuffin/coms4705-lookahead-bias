# Final report

The team edits and compiles the [COMS 4705 final report in Overleaf](https://www.overleaf.com/project/6b208c2e0e24f506d7042b17). Download the current PDF there. This directory contains the supporting files and the script that generates the figures and tables.

The course template uses NeurIPS 2019 style. The 6-8 page limit includes figures and tables and excludes references. Place team contributions before the references and omit the appendix.

## Report assets

- The main comparison in Table 2 and Figure 1 builds on the milestone table and figure scripts.
- The other tables (`tables/*.tex`) and Figure 2 (`figures/ablation_strict.pdf`) are written by `make_final_assets.py`. It reads `results/lookahead_ablation.md`, `results/lookahead_final.md` and `results/wikipedia_popularity/report.md`.
- Numbers in the text come from those files and from `results/lookahead_errors.md`, `results/lookahead_followups.md` and `results/lookahead_lr.md`.

Run the following command from the repository root to regenerate the figures and tables.

```sh
uv run python project_documents/final/make_final_assets.py
```
