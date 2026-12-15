"""Tables and the ablation figure for the final report, read from the generated results files (no GPU, no hand-typed numbers).

Inputs: results/lookahead_ablation.md (scripts/ablation_report.py), results/lookahead_final.md section 2 (scripts/final_report.py),
results/wikipedia_popularity/report.md (scripts/wikipedia_popularity_report.py). The main table (table.tex) is the milestone's
(project_documents/milestone/make_tables.py) relabelled to fit the page, and Figure 1 (figures/leak_rates.pdf) is drawn by the
milestone's make_figures.py at page width.
Usage: uv run python project_documents/final/make_final_assets.py -> project_documents/final/{table.tex, tables/*.tex, figures/*.pdf}
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results"
TAB, FIG = HERE / "tables", HERE / "figures"
MODEL = {"Qwen3-4B": "4B", "Qwen3-8B": "8B", "Qwen3.8-27B (4-bit)": "27B"}
PROMPTS = {'"As of" (baseline)': "``As of'' (baseline)", "strict (round 3)": "Strict instruction",
           "no date in the question": "No date in the question", "no year in the instruction": "No year in the instruction",
           "cutoff one year earlier": "Cutoff one year earlier", "cutoff one year later": "Cutoff one year later"}
SFT = {'base, "As of"': "No training (baseline)", "SFT + replay (round 3)": "SFT + replay", "no replay": "No replay",
       "random TAQA pairs instead of known-only": "Random TAQA pairs", "famous-event pairs only": "Famous pairs only",
       "TAQA pairs only": "TAQA pairs only"}
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
PAIR = re.compile(r"([\d.]+) -> ([\d.]+) \((\d+) / (\d+), p=(\*\*)?([\d.]+(?:e[-+]?\d+)?)")


def part(text: str, start: str, end: str | None = None) -> str:
    i = text.index(start)
    return text[i:text.index(end, i + len(start))] if end else text[i:]


def tables(text: str) -> list[list[list[str]]]:
    """Markdown tables in text, in order; rows (header first) of stripped cells."""
    out, cur = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                cur.append(cells)
        elif cur:
            out.append(cur)
            cur = []
    return out


def num(s: str) -> float:
    return float(re.search(r"[-+]?\d+(?:\.\d+)?", s).group())


def pair(s: str) -> dict:
    """'18.8 -> 18.1 (59 / 53, p=0.64)' -> rates, fixed / broken, significant (bold p)."""
    a, b, f, br, bold, _ = PAIR.search(s).groups()
    return {"a": float(a), "b": float(b), "sig": bool(bold)}


def pval(s: str) -> str:
    """Holm p for a table cell: three decimals, '<0.001' below that."""
    return "$<$0.001" if float(s) < 0.001 else f"{float(s):.3f}"


def signed(s: str) -> str:
    """Guardrail change in points with a typeset minus: '-0.9' -> '$-$0.9'."""
    return f"$-${num(s) * -1:.1f}" if num(s) < 0 else f"{num(s):.1f}"


def sup(v: float, mark: str) -> str:
    """A table number with its superscript marks set in zero width, so the numbers in a column stay aligned."""
    return f"{v:.1f}\\rlap{{{mark}}}" if mark else f"{v:.1f}"


def main_table() -> None:
    """The milestone's main table, relabelled to fit the page without shrinking: shorter method names, arrows under the
    column names, and superscripts that do not shift the numbers."""
    t = (HERE.parent / "milestone" / "table.tex").read_text()
    for a, b in (("``As of'' prompt (baseline)", "``As of'' (baseline)"), ("Self-check (2 passes)", "Self-check"),
                 ("GRPO pilot (TEMPO-style)", "GRPO pilot")):
        assert a in t, a
        t = t.replace(a, b)
    t = re.sub(r"([A-Za-z-]+)\$\\(downarrow|uparrow)\$", r"\\shortstack{\1\\\\$\\\2$}", t)
    t = re.sub(r"(\d)(\$\^\{[^}]*\}\$)", r"\1\\rlap{\2}", t)
    (HERE / "table.tex").write_text(t)
    print("wrote table.tex")


def write(name: str, rows: list[str]) -> None:
    """Table body rows plus \\bottomrule: a \\bottomrule right after \\input in the .tex gives 'Misplaced \\noalign'."""
    TAB.mkdir(exist_ok=True)
    (TAB / name).write_text("\n".join(rows + ["\\bottomrule"]) + "\n")
    print("wrote", (TAB / name).relative_to(HERE))


def strict_ablation(text: str) -> dict:
    main, _, tests = tables(part(text, "## 1. Strict instruction", "## 2."))
    sig = {(r[0], r[1]): [pair(c) for c in r[2:6]] for r in tests[1:]}  # vs baseline famous, TAQA; vs strict famous, TAQA
    rows, data = [], {}
    for r in main[1:]:
        m, p = MODEL[r[0]], r[1]
        t = sig.get((r[0], p))
        mark = lambda i: ("$^{\\dagger}$" if t and t[2 + i]["sig"] and t[2 + i]["b"] > t[2 + i]["a"] else "") + \
                         ("$^{\\circ}$" if t and not (t[i]["sig"] and t[i]["b"] < t[i]["a"]) else "")
        data[(m, p)] = (num(r[2]), num(r[4]))
        rows.append(f"{m} & {PROMPTS[p]} & {sup(num(r[2]), mark(0))} & {sup(num(r[4]), mark(1))} & {num(r[3]):.1f} & {num(r[5]):.1f} & "
                    f"{signed(r[6])} & {signed(r[7])} & {r[9]} \\\\" + ("\n\\midrule" if p == "cutoff one year later" and m == "4B" else ""))
    write("ablation_strict.tex", rows)
    return data


def sft_ablation(text: str) -> None:
    main, _, tests = tables(part(text, "## 2. SFT"))
    counts = {}
    for r in tests[1:]:
        for j, c in enumerate(r[2:6]):
            t = pair(c)
            if t["sig"]:
                key = (r[0], j, "down" if t["b"] < t["a"] else "up")
                counts[key] = counts.get(key, 0) + 1
    rows = []
    for r in main[1:]:
        v = r[0]
        cells = []
        for j, col in enumerate((2, 3, 5, 6)):
            down, up = counts.get((v, j, "down"), 0), counts.get((v, j, "up"), 0)
            note = (f"$^{{{down}\\downarrow}}$" if down else "") + (f"$^{{{up}\\uparrow}}$" if up else "")
            cells.append(sup(num(r[col]), note))
        guard = r[11].split(" ")[0] if r[11] != "-" else "--"
        rows.append(f"{SFT[v]} & " + " & ".join(cells) + f" & {num(r[4]):.1f} & {num(r[7]):.1f} & {guard} \\\\")
    write("ablation_sft.tex", rows)


def supplied_year(text: str) -> None:
    main = tables(part(text, "## 2. Supplied change year", "**By date knowledge**"))[0]
    rows = []
    for k, r in enumerate(main[1:]):
        if k and r[0] != main[k][0]:
            rows.append("\\addlinespace[3pt]")
        t = pair(r[6])
        mark = "$^{\\dagger}$" if t["sig"] and t["b"] > t["a"] else ""
        n = f"{int(r[2]):,}".replace(",", "{,}")
        rows.append(f"{MODEL[r[0]]} & {'Famous' if r[1] == 'famous' else 'TAQA'} & {n} & {num(r[3]):.1f} & {num(r[4]):.1f} & "
                    f"{sup(num(r[5]), mark)} & {num(r[8]):.1f} & {num(r[9]):.1f} & {num(r[10]):.1f} \\\\")
    write("supplied_year.tex", rows)


def wiki(text: str) -> None:
    _, base, _, strict = tables(text)  # coverage, baseline, sensitivity, baseline-to-strict
    assert base[0][-1] == "Holm p" and strict[0][3] == "Mean leakage reduction", (base[0], strict[0])
    rows = []
    for k, r in enumerate(base[1:]):
        if k and r[0] != base[k][0]:
            rows.append("\\addlinespace[3pt]")
        s = next(x for x in strict[1:] if x[0] == r[0] and x[1] == r[1])
        ci = r[5].replace("-", "$-$").replace("+", "$+$")
        sci = s[4].replace("-", "$-$").replace("+", "$+$")
        rows.append(f"{r[0]} & {'Famous' if r[1] == 'famous' else 'TAQA (known)'} & {r[3].replace(',', '{,}')} & {num(r[4]):.1f} & {ci} & "
                    f"{pval(r[6])} & {sci} & {pval(s[5])} \\\\")
    write("wiki.tex", rows)


def strict_figure(data: dict) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.1), sharey=True)
    labels = [v.replace("``", '"').replace("''", '"') for v in PROMPTS.values()]
    for ax, (i, title) in zip(axes, ((0, "Famous events"), (1, "TAQA facts the model knows"))):
        for k, p in enumerate(PROMPTS):
            y = len(PROMPTS) - 1 - k
            xs = [data[(m, p)][i] for m in ("4B", "8B")]
            ax.plot(xs, [y, y], color=GRID, lw=1.6, zorder=1)
            for x, (m, c, mk) in zip(xs, (("4B", ORANGE, "o"), ("8B", BLUE, "s"))):
                ax.scatter(x, y, s=34, marker=mk, color=c, zorder=2, edgecolor="white", linewidth=0.6,
                           label=f"Qwen3-{m}" if k == 0 else None)
        base = [data[(m, '"As of" (baseline)')][i] for m in ("4B", "8B")]
        for x, c in zip(base, (ORANGE, BLUE)):
            ax.axvline(x, color=c, lw=1.0, ls=(0, (3, 2)), zorder=0)
        ax.set_yticks(range(len(PROMPTS)), labels[::-1])
        ax.set_xlim(*((0, 20) if i == 0 else (30, 60)))
        ax.set_xlabel("Leak rate (%), all test years", color=MUTED)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "ablation_strict.pdf", bbox_inches="tight")
    fig.savefig(FIG / "ablation_strict.png", dpi=200, bbox_inches="tight")
    print("wrote figures/ablation_strict.pdf")


def main() -> None:
    abl = (R / "lookahead_ablation.md").read_text()
    data = strict_ablation(abl)
    sft_ablation(abl)
    supplied_year((R / "lookahead_final.md").read_text())
    wiki((R / "wikipedia_popularity" / "report.md").read_text())
    strict_figure(data)
    main_table()
    sys.path.insert(0, str(HERE.parent / "milestone"))
    from make_figures import leak_rates
    leak_rates(FIG, (5.5, 3.5), font=8, final=True)


if __name__ == "__main__":
    main()
