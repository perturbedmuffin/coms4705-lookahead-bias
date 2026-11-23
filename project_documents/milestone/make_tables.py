"""Milestone table from saved summaries (no GPU, no hand-typed numbers).

Per model and method: famous leak on train years, famous leak on held-out years (2015, 2020), famous year-Y accuracy, TAQA
leak among known pairs (all years). Trained methods: mean over the training seeds that exist. Guardrail mark per model:
fails = TriviaQA or NQ "contains" drops > 2 points vs plain questions (in any seed); * = passes on "contains" but exact
match drops > 2 points. Same rule as scripts/round3_report.py.
Usage: uv run python project_documents/milestone/make_tables.py -> project_documents/milestone/table.tex (and a plain-text copy on stdout)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = Path(__file__).resolve().parent
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
METHODS = {"base": "``As of'' prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot demos",
           "selfcheck": "Self-check (2 passes)", "timeline": "Timeline-first", "sft": "LoRA SFT + replay",
           "dpo": "Year-swapped DPO", "grpo": "GRPO pilot (TEMPO-style)"}
SEEDS = ["", "_s1", "_s2"]


def load(run: str):
    p = R / f"lookahead_{run}" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def guard(m: str, run: str) -> str:
    plain, g = load(f"r3_{m}_plain_guard"), load(run)
    if not (plain and g):
        return "?"
    drop = lambda k: 100 * min(g[s][k] - plain[s][k] for s in ("triviaqa", "nq"))
    return "fail" if drop("contains") < -2 else ("pass*" if drop("em") < -2 else "pass")


def cell(m: str, meth: str) -> dict | None:
    rows = []
    for s in SEEDS:
        fa, ta = load(f"r3_{m}_{meth}{s}_famous"), load(f"r3_{m}_{meth}{s}_taqa")
        if not (fa and ta):
            continue
        rows.append({"leak": 100 * fa["train_years"]["leak"]["rate"], "ho": 100 * fa["heldout_years"]["leak"]["rate"],
                     "acc": 100 * fa["all_years"]["pre"]["rate"], "taqa": 100 * ta["all_years"]["leak_given_known"]["rate"],
                     "recent": 100 * fa["recent_control"]["correct"], "guard": guard(m, f"r3_{m}_{meth}{s}_guard")})
    if not rows:
        return None
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("leak", "ho", "acc", "taqa", "recent")}
    out["sd"] = {k: float(np.std([r[k] for r in rows])) for k in ("leak", "ho", "acc", "taqa")}
    gs = [r["guard"] for r in rows]
    out["guard"] = "fail" if "fail" in gs else ("pass*" if "pass*" in gs else ("?" if "?" in gs else "pass"))
    out["n_seeds"] = len(rows)
    out["n_guard_fail"] = gs.count("fail")
    return out


def main() -> None:
    data = {m: {meth: cell(m, meth) for meth in METHODS} for m in MODELS}
    mark = {"pass": "", "pass*": "$^{*}$", "fail": "$^{\\times}$", "?": "$^{?}$"}
    lines = [r"\begin{tabular}{l" + "rrrr" * len(MODELS) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{n}}}" for n in MODELS.values()) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(MODELS))),
             "Method & " + " & ".join(["Leak$\\downarrow$ & Held-out$\\downarrow$ & Acc$\\uparrow$ & TAQA$\\downarrow$"] * len(MODELS)) + r" \\", r"\midrule"]
    text = []
    short = {"q4": "4B", "q8": "8B", "q38hf": "27B"}
    md = ["| Method | " + " | ".join(f"{short[m]} {k}" for m in MODELS for k in ("Leak", "Held-out", "Acc", "TAQA")) + " |",
          "|---" * (1 + 4 * len(MODELS)) + "|"]  # same cells as table.tex, for the repo README
    for meth, name in METHODS.items():
        if not any(data[m][meth] for m in MODELS):
            continue
        if meth == "sft":
            lines.append(r"\midrule")
        cells = []
        for m in MODELS:
            c = data[m][meth]
            if not c:
                cells += ["--"] * 4
                continue
            cells += [f"{c['leak']:.1f}", f"{c['ho']:.1f}", f"{c['acc']:.1f}" + mark[c["guard"]], f"{c['taqa']:.1f}"]
            text.append(f"{m:6s} {meth:10s} seeds={c['n_seeds']} leak={c['leak']:.1f}±{c['sd']['leak']:.1f} ho={c['ho']:.1f}±{c['sd']['ho']:.1f} "
                        f"acc={c['acc']:.1f}±{c['sd']['acc']:.1f} taqa={c['taqa']:.1f}±{c['sd']['taqa']:.1f} recent={c['recent']:.1f} "
                        f"guard={c['guard']} (fails in {c['n_guard_fail']} seed(s))")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
        md.append(f"| {name.replace(chr(96) * 2, chr(34)).replace(chr(39) * 2, chr(34))} | " + " | ".join(c.replace("$^{*}$", "\\*").replace("$^{\\times}$", " ✗").replace("$^{?}$", "?") for c in cells) + " |")
    lines.extend((OUT / "date_recall_rows.tex").read_text().splitlines())
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table.tex").write_text("\n".join(lines) + "\n")
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    sd_max = max(v for m in MODELS for meth in ("sft", "dpo", "grpo") if data[m][meth] and data[m][meth]["n_seeds"] > 1
                 for v in data[m][meth]["sd"].values())
    print("\n".join(text))
    print(f"max seed sd over trained cells: {sd_max:.1f}")


if __name__ == "__main__":
    main()
