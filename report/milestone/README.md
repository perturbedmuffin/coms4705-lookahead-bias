# Milestone report

Open [milestone.pdf](milestone.pdf) for the compiled draft. Jaehyung's additions and editorial changes remain red, including
the date-recall rows in Table 1 and all of Table 2. The TA mentor is Yenna Hwang; Jaehyung Park's affiliation is the Department
of Industrial Engineering and Operations Research (IEOR). The main text is two pages; tables, figures, and references follow.

The date-recall protocol, cached outputs, and numerical audit are documented in [experiments/date_recall](../../experiments/date_recall/README.md).
Evaluation and Results each contain two labeled bullet points: method comparison and date recall. The hypothesis remains unconfirmed; correct
date recall did not consistently predict a larger benefit from strict prompting.

From the repository root:

```sh
python3 experiments/date_recall/audit_results.py
python3 report/milestone/make_tables.py
cd report/milestone
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build milestone.tex
cp build/milestone.pdf milestone.pdf
```

Use a standard LaTeX installation with `latexmk`, BibTeX, `microtype`, and `nicefrac`, or upload this folder to Overleaf.
The course's `neurips_2019.sty` is included. The existing figure generator is `make_figures.py`; those figures continue to show
the original larger evaluation, while the added date-recall subset is reported separately in Tables 1 and 2.

`make_tables.py` includes `date_recall_rows.tex`; the audit regenerates that fragment plus `diagnostic_probes.tex` and the
supplementary `diagnostic_overall.tex`. The latter remains available as an aggregate summary but is not included as an extra page.
