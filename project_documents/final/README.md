# Final report

`final_report.tex` is the final project report. It follows the course's final template (Overleaf "COMS4705: Final Project Template (F2026)"): NeurIPS-2019 style, 6–8 pages including figures and tables but excluding references, no appendix, and a Team contributions paragraph before the references. The team edits it in the Overleaf project "COMS4705 Final Project Report" (https://www.overleaf.com/project/6b208c2e0e24f506d7042b17). Copy any Overleaf edits back here. `final_report.pdf` is the Overleaf build of Dec 14 (10 pages; main text ends on page 8).

Every number comes from a generated results file:

- Table 1 (`table.tex`) and Figure 1 (`figures/leak_rates.pdf`) are copied from `../milestone/`; their generators are `../milestone/make_tables.py` and `make_figures.py`.
- The other tables (`tables/*.tex`) and Figure 2 (`figures/ablation_strict.pdf`) are written by `make_final_assets.py`. It reads `results/lookahead_ablation.md`, `results/lookahead_final.md` and `results/wikipedia_popularity/report.md`.
- Numbers in the text come from those files and from `results/lookahead_errors.md`, `results/lookahead_followups.md` and `results/lookahead_lr.md`.

From the repository root:

```sh
uv run python project_documents/final/make_final_assets.py
cd project_documents/final
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build final_report.tex
```
