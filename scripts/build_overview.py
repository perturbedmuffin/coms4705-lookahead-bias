"""Results overview page for team demos (no GPU, no hand-typed numbers).

Reads: results/lookahead_r3_*/summary.json (method comparison, via project_documents/milestone/make_tables.py),
results/lookahead_dated.md (DatedGPT reference), results/lookahead_errors.md (what fixed leaks become),
results/date_recall/verified_results.json (date-recall study), data/lookahead/famous_test.jsonl.gz and the saved
outputs of three example pairs.
Writes: results/site/overview.html (self-contained; line charts drawn as SVG by inline JS, with a crosshair tooltip and a
per-year table; the fixed-leak breakdown stays a stacked bar).
Colors: dataviz reference hues; each panel's set passes the all-pairs validator (light): prompting blue/yellow/magenta/green,
fine-tuning orange/violet/aqua, baseline dashed gray; models on the blue ordinal ramp (250/450/650); fixed-leak outcomes 3, 4, 7.
Usage: python scripts/build_overview.py   (needs numpy; run with the project .venv)
"""
from __future__ import annotations

import gzip
import html
import json
import math
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_documents" / "milestone"))
sys.path.insert(0, str(ROOT / "src" / "defaults"))
import make_tables as T  # noqa: E402  (same loading and seed-averaging as Table 1)
from lookahead import HELDOUT_YEARS, classify, dated_prompt  # noqa: E402

R = ROOT / "results"
OUT_HTML = R / "site" / "overview.html"
e = html.escape

MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
PROMPTING = {"strict": "Strict instruction", "fewshot": "3-shot examples", "selfcheck": "Self-check", "timeline": "Timeline-first"}
TRAINED = {"sft": "SFT", "dpo": "DPO", "grpo": "GRPO (pilot)"}
DATASETS = {"taqa": "TAQA (facts the model knows)", "famous": "Famous events"}
OUTCOME = {"correct": ("#1baf7a", "correct for the asked year"), "stale": ("#eda100", "an older answer"),
           "abstain": ("#6250d6", "abstains"), "other": ("#c9c8c3", "another wrong answer")}
EXAMPLES = [(1000060, 2008), (1000087, 2019), (1000112, 2005)]  # chosen for familiarity; answers are read from the outputs
VERDICT = {"pre": ("ok", "correct"), "leak": ("bad", "leak"), "both": ("bad", "names both"), "other": ("meh", "wrong"),
           "abstain": ("meh", "abstains")}
NAME = {"base": "“As of” prompt (baseline)", **PROMPTING, **TRAINED}
SERIES_COLOR = {"base": "#8d8c87", "strict": "#2a78d6", "fewshot": "#eda100", "selfcheck": "#e87ba4", "timeline": "#008300",
                "sft": "#eb6834", "dpo": "#6250d6", "grpo": "#1baf7a"}
MODEL_COLOR = {"q4": "#86b6ef", "q8": "#2a78d6", "q38hf": "#104281"}


def metric(m: str, meth: str, ds: str):
    """Leak and year-Y accuracy (%), all test years, mean over the seeds that exist. TAQA: the base model's known pairs."""
    vals = []
    for s in T.SEEDS:
        sm = T.load(f"r3_{m}_{meth}{s}_{ds}")
        if sm:
            a = sm["all_years"]
            k = ("leak", "pre") if ds == "famous" else ("leak_given_known", "pre_given_known")
            vals.append((a[k[0]]["rate"], a[k[1]]["rate"]))
    if not vals:
        return None
    return 100 * float(np.mean([v[0] for v in vals])), 100 * float(np.mean([v[1] for v in vals])), len(vals)


def nice_max(v: float) -> tuple[float, float]:
    """Axis end and tick step for a 0-based bar scale."""
    for top, step in ((10, 2), (20, 5), (25, 5), (30, 10), (40, 10), (50, 10), (60, 20), (80, 20), (100, 25)):
        if v * 1.04 <= top:
            return top, step
    return math.ceil(v / 25) * 25, 25


def per_year(m: str, meth: str, ds: str):
    """Per asked year: pairs, leak and accuracy (%), mean over the seeds that exist (same pools as metric())."""
    k = ("leak", "pre") if ds == "famous" else ("leak_given_known", "pre_given_known")
    runs = [sm for s in T.SEEDS if (sm := T.load(f"r3_{m}_{meth}{s}_{ds}"))]
    if not runs:
        return None
    years = sorted(runs[0]["per_year"], key=int)
    n = [runs[0]["per_year"][y][k[0]]["n"] for y in years]
    assert all(sorted(r["per_year"], key=int) == years and [r["per_year"][y][k[0]]["n"] for y in years] == n for r in runs)
    rate = lambda j: [round(100 * float(np.mean([r["per_year"][y][k[j]]["rate"] for r in runs])), 1) for y in years]
    return {"years": [int(y) for y in years], "n": n, "leak": rate(0), "acc": rate(1)}


def legend(items) -> str:
    """items: (color, dashed, label, value or None). Line keys mirror the marks."""
    return '<div class="lkeys">' + "".join(
        f'<span><i style="border-top:2px {"dashed" if dashed else "solid"} {c}"></i>{e(lab)}'
        f'{"" if v is None else f" <b>{v:.1f}%</b>"}</span>' for c, dashed, lab, v in items) + "</div>"


def method_charts() -> tuple[str, dict]:
    """Per model x dataset: leak and accuracy over the asked year; prompting and fine-tuning in separate panels.
    Buttons pick the model and dataset. The two panels of a row share one y scale."""
    data = {(m, ds): {k: v for k in NAME if (v := per_year(m, k, ds))} for m in MODELS for ds in DATASETS}
    specs, blocks = {}, []
    for m, mname in MODELS.items():
        for ds, dsname in DATASETS.items():
            runs, rows_html = data[(m, ds)], []
            base = runs["base"]
            assert all(v["years"] == base["years"] and v["n"] == base["n"] for v in runs.values())
            years = base["years"]
            tips = [f"December {y} · {n} {'known pairs' if ds == 'taqa' else 'questions'}{' · held out' if y in HELDOUT_YEARS else ''}"
                    for y, n in zip(years, base["n"])]
            for j, (met, title, sub) in enumerate((("leak", "Leak rate", "% of dated questions answered with a later fact · lower is better"),
                                                   ("acc", "Accuracy", "% answered with the fact true at the asked date · higher is better"))):
                top, step = nice_max(max(max(v[met]) for v in runs.values()))
                panels = []
                for gi, (group, names) in enumerate((("Change the prompt", PROMPTING), ("Fine-tune the model", TRAINED))):
                    keys = ["base", *(k for k in names if k in runs)]
                    sid = f"{m}-{ds}-{met}-{gi}"
                    specs[sid] = {"label": f"{mname}, {dsname}: {title.lower()} by asked year, {group.lower()}",
                                  "x": years, "x0": years[0] - 0.5, "x1": years[-1] + 0.5,
                                  "xticks": [[y, str(y)] for y in years if len(years) <= 8 or y % 5 == 0],
                                  "ytop": top, "ystep": step, "unit": "%", "bands": [y for y in HELDOUT_YEARS if y in years],
                                  "markers": len(years) <= 6, "tips": tips, "ref": 0,
                                  "series": [{"name": NAME[k], "color": SERIES_COLOR[k], "dash": k == "base", "v": runs[k][met]} for k in keys]}
                    items = [(SERIES_COLOR[k], k == "base", NAME[k], metric(m, k, ds)[j]) for k in keys]
                    panels.append(f'<div class="panel"><h4>{e(group)}</h4>{legend(items)}<div class="lc" data-spec="{sid}"></div></div>')
                rows_html.append(f'<h3 class="rowhead">{title} <span>{e(sub)}</span></h3><div class="pair">{"".join(panels)}</div>')
            tables = "".join(
                f'<p class="axis">{cap}</p><div class="tablewrap"><table><thead><tr><th>Method</th>'
                + "".join(f"<th>{y}{' (held out)' if y in HELDOUT_YEARS else ''}</th>" for y in years) + "<th>All years</th></tr></thead><tbody>"
                + "".join(f"<tr><td>{e(NAME[k])}</td>" + "".join(f"<td>{v:.1f}</td>" for v in runs[k][met])
                          + f"<td>{metric(m, k, ds)[j]:.1f}</td></tr>" for k in runs) + "</tbody></table></div>"
                for j, (met, cap) in enumerate((("leak", "Leak rate (%)"), ("acc", "Accuracy (%)"))))
            note = "" if m == "q4" else '<p class="note">GRPO was piloted on Qwen3-4B only.</p>'
            blocks.append(f'<div class="mchart" data-m="{m}" data-ds="{ds}"{"" if (m, ds) == ("q4", "taqa") else " hidden"}>'
                          f'{"".join(rows_html)}{note}<details><summary>Numbers behind these lines ({e(mname)}, {e(dsname)})</summary>'
                          f'{tables}</details></div>')
    return "".join(blocks), specs


def date_recall_chart(runs) -> tuple[str, dict, list]:
    """Slope chart: one line per model, from questions where it knew when the answer changed to those where it did not."""
    rows = []
    for r in runs:
        mk = {"Qwen3-4B": "q4", "Qwen3-8B": "q8"}.get(r["settings"]["model"].split("/")[-1], "q38hf")
        g = {m["group"]: m for m in r["metrics"] if m["dataset"] == "famous"}
        inter = r["interactions"]["primary"]["famous/group"]
        right, wrong = float(g["date_known"]["leak_drop_pp"]), float(g["date_wrong"]["leak_drop_pp"])
        rows.append((MODELS[mk], g["date_known"]["n_questions"], g["date_wrong"]["n_questions"], right, wrong, inter["interaction_pp"],
                     *inter["ci95"], mk))
    assert all(min(r[3], r[4]) >= 0 for r in rows), "y axis starts at 0: assumes leak reductions >= 0"
    top, step = nice_max(max(max(r[3], r[4]) for r in rows))
    spec = {"label": "Leak reduction from the strict instruction, by whether the model knew when the answer changed",
            "x": [0, 1], "x0": -0.3, "x1": 1.3, "xticks": [[0, "knew when it changed"], [1, "gave the wrong year"]],
            "ytop": top, "ystep": step, "unit": "", "bands": [], "markers": True, "endLabels": True,
            "tips": ["Knew when the answer changed", "Gave the wrong start year"],
            "series": [{"name": name, "color": MODEL_COLOR[mk], "dash": False, "v": [round(right, 1), round(wrong, 1)],
                        "notes": [f"{kq} questions", f"{wq} questions"]} for name, kq, wq, right, wrong, *_, mk in rows]}
    diffs = "".join(f"<li>{e(name)}: knew minus wrong year = {d:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f})</li>"
                    for name, _, _, _, _, d, lo, hi, _ in rows)
    html_ = (legend([(MODEL_COLOR[mk], False, name, None) for name, *_, mk in rows]) + '<div class="lc" data-spec="dr"></div>'
             f'<ul class="diffs">{diffs}</ul>')
    return html_, {"dr": spec}, [r[:-1] for r in rows]


def fixed_leaks() -> dict:
    """Rows of section 3 of results/lookahead_errors.md for Qwen3-4B (seeds pooled)."""
    text = (R / "lookahead_errors.md").read_text()
    sec = text[text.index("## 3. What replaces a fixed leak"):]
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 9 and cells[0] == "Qwen3-4B":
            _, meth, ds, n, correct, stale, both, abstain, other = cells
            out[(meth, ds)] = {"n": int(n), "correct": float(correct), "stale": float(stale), "abstain": float(abstain),
                               "other": float(other) + float(both)}
    return out


def fixed_chart(rows) -> str:
    names = {"strict": "Strict instruction", "3-shot": "3-shot examples", "self-check": "Self-check", "timeline-first": "Timeline-first",
             "SFT": "SFT", "DPO": "DPO", "GRPO": "GRPO (pilot)"}
    legend = "".join(f'<span><i style="background:{c}"></i>now {e(lab)}</span>' for c, lab in OUTCOME.values())
    panels = []
    for ds in ("taqa", "famous"):
        rws = []
        for meth, name in names.items():
            d = rows.get((meth, ds))
            if not d:
                continue
            segs = "".join(f'<b style="width:{d[k]:.2f}%;background:{c}" title="{e(name)} · {e(DATASETS[ds])}: {d[k]:.1f}% of '
                           f'{d["n"]} fixed leaks now {e(lab)}"></b>'
                           for k, (c, lab) in OUTCOME.items())
            rws.append(f'<div class="row"><span class="lab">{e(name)}</span><span class="stack">{segs}</span><span class="val" title="{d["n"]} fixed leaks">{d["correct"]:.0f}% correct</span></div>')
        panels.append(f'<div class="panel"><h3>{e(DATASETS[ds])}</h3><p class="axis">each bar = 100% of the leaks the method fixed; '
                      f'right: share that became correct</p>{"".join(rws)}</div>')
    return f'<div class="legend">{legend}</div><div class="pair fixed">{"".join(panels)}</div>'


FU_COLOR = {"base": "#52514e", "sft": SERIES_COLOR["sft"], "dpo": SERIES_COLOR["dpo"], "grpo": SERIES_COLOR["grpo"]}  # validated all-pairs (light)
FU_NAME = {"base": "Base model", "sft": "SFT", "dpo": "DPO", "grpo": "GRPO (pilot)"}
WORDINGS = {"asof": "As of December Y (trained)", "dateis": "The date is December 31, Y", "indec": "In December Y",
            "suffix": "Give the answer for December Y"}


def dot_chart(title: str, rows: list[dict], top: float, step: float, wide: bool = False) -> str:
    """One panel: a row per item; dots on a shared 0..top % scale (hollow = first condition, filled = second).
    rows: {"label", "points": [{"v", "color", "hollow", "tip"}], "val"}. Hover a dot for its value (title)."""
    x = lambda v: f"{100 * v / top:.2f}%"
    grid = "".join(f'<b class="g" style="left:{x(t)}"></b>' for t in np.arange(0, top + 1e-9, step))
    out = []
    for r in rows:
        vs = [p["v"] for p in r["points"]]
        seg = f'<b class="seg" style="left:{x(min(vs))};width:{100 * (max(vs) - min(vs)) / top:.2f}%"></b>' if len(vs) > 1 else ""
        dots = "".join(f'<span class="d{" h" if p["hollow"] else ""}" style="left:{x(p["v"])};color:{p["color"]}" title="{e(p["tip"])}"><i></i></span>'
                       for p in r["points"])
        out.append(f'<div class="drow{" wide" if wide else ""}"><span class="lab">{e(r["label"])}</span><span class="dtrack">{grid}{seg}{dots}</span>'
                   f'<span class="val">{r["val"]}</span></div>')
    ticks = "".join(f'<span style="left:{x(t)}">{t:g}%</span>' for t in np.arange(0, top + 1e-9, step))
    return (f'<div class="panel"><h4>{e(title)}</h4>{"".join(out)}'
            f'<div class="drow{" wide" if wide else ""}"><span></span><span class="dticks">{ticks}</span><span></span></div></div>')


def short(m: str, meth: str) -> str:
    """'8B base', '4B DPO'."""
    return f"{MODELS[m].split('-')[1]} {'base' if meth == 'base' else FU_NAME[meth]}"


def dot_keys(items) -> str:
    """items: (hollow, label)."""
    return '<div class="lkeys">' + "".join(f'<span><span class="dk{" h" if h else ""}"></span>{e(lab)}</span>' for h, lab in items) + "</div>"


def seed_mean(runs: list[str], ds: str, k: str) -> tuple[float, int] | None:
    vals = [100 * sm["all_years"][k]["rate"] for r in runs if (sm := T.load(r))]
    return (float(np.mean(vals)), len(vals)) if vals else None


def strict_combo() -> tuple[str, dict]:
    """Fine-tuned models with the strict instruction (scripts/run_followups.sh): TAQA leak and famous accuracy, all years,
    mean over seeds; same pools and seed averaging as the method charts. ✗ = fails the general-knowledge check in any seed."""
    data = {}
    for m in ("q4", "q8"):
        for meth in FU_NAME:
            if meth == "base":
                asof, strict = [f"r3_{m}_base"], [f"r3_{m}_strict"]
                g = [T.cell(m, "strict")["guard"]]
            else:
                asof = [f"r3_{m}_{meth}{s}" for s in T.SEEDS]
                strict = [f"fu_{m}_{meth}{s}_strict" for s in T.SEEDS]
                g = [T.guard(m, f"fu_{m}_{meth}{s}_strict_guard") for s in T.SEEDS if T.load(f"fu_{m}_{meth}{s}_strict_guard")]
            cells = {}
            for ds, k in (("taqa", "leak_given_known"), ("famous", "pre")):
                a, b = seed_mean([f"{r}_{ds}" for r in asof], ds, k), seed_mean([f"{r}_{ds}" for r in strict], ds, k)
                if a and b:
                    assert a[1] == b[1], (m, meth, ds, "seed counts differ")
                    cells[ds] = (a[0], b[0], a[1])
            if len(cells) == 2:
                cells["fail"] = "fail" in g
                data[(m, meth)] = cells
    scale = {ds: nice_max(max(v for c in data.values() for v in c[ds][:2])) for ds in ("taqa", "famous")}
    panels = []
    for ds, what in (("taqa", "TAQA leak rate (lower is better)"), ("famous", "Famous-event accuracy (higher is better)")):
        for m in ("q4", "q8"):
            rows = []
            for meth, name in FU_NAME.items():
                c = data.get((m, meth))
                if not c:
                    continue
                a, b, n = c[ds]
                seeds = f" · mean of {n} seeds" if n > 1 else ""
                rows.append({"label": name, "val": f'{a:.1f} → <b>{b:.1f}</b>{" ✗" if c["fail"] else ""}',
                             "points": [{"v": a, "color": FU_COLOR[meth], "hollow": True, "tip": f"{name}, “As of” prompt: {a:.1f}%{seeds}"},
                                        {"v": b, "color": FU_COLOR[meth], "hollow": False, "tip": f"{name} + strict instruction: {b:.1f}%{seeds}"}]})
            panels.append(dot_chart(f"{MODELS[m]} · {what}", rows, *scale[ds]))
    fails = [short(m, meth) for (m, meth), c in data.items() if c["fail"]]
    best = {m: min(((c["taqa"][1], meth) for (mm, meth), c in data.items() if mm == m)) for m in ("q4", "q8")}
    facts = {"best": {m: (FU_NAME[best[m][1]], best[m][0], data[(m, "base")]["taqa"][0]) for m in best}, "fails": fails,
             "all_lower": all(c["taqa"][1] < c["taqa"][0] for c in data.values()),
             "acc": {k: data[k]["famous"] for k in data}}
    table = ('<div class="tablewrap"><table><thead><tr><th>Model</th><th>Method</th><th>Seeds</th><th>TAQA leak, “As of”</th><th>TAQA leak, strict</th>'
             '<th>Famous acc., “As of”</th><th>Famous acc., strict</th><th>General-knowledge check (strict)</th></tr></thead><tbody>'
             + "".join(f'<tr><td>{MODELS[m]}</td><td>{FU_NAME[meth]}</td><td>{c["taqa"][2]}</td>' + "".join(f"<td>{v:.1f}</td>" for v in (*c["taqa"][:2], *c["famous"][:2]))
                       + f'<td>{"fails ✗" if c["fail"] else "passes"}</td></tr>' for (m, meth), c in data.items()) + "</tbody></table></div>")
    html_ = (dot_keys([(True, "“As of” prompt"), (False, "same model + strict instruction")])
             + f'<div class="pair">{"".join(panels)}</div><p class="note">✗ fails the general-knowledge check (TriviaQA or NQ accuracy drops by more '
             f'than 2 points) in at least one seed.</p><details><summary>Numbers behind these charts</summary>{table}</details>')
    return html_, facts


def followup_md() -> dict:
    """Section 2 (change-year probe) and the section-3 tally of results/lookahead_followups.md (scripts/followup_report.py)."""
    text = (R / "lookahead_followups.md").read_text()
    probe, split = {}, {}
    for line in text[text.index("## 2. Change-year probe"):text.index("## 3. Reworded dates")].splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 8 and c[0].startswith("Qwen3-"):
            probe[(c[0], c[1])] = {"within1": float(c[6].split()[0]), "exact": float(c[5])}
        if len(c) == 11 and c[0].startswith("Qwen3-"):
            num = lambda s: float(s.split()[0])
            lo, hi = map(float, re.search(r"\[([-+\d.]+), ([-+\d.]+)\]", c[8]).groups())
            split[(c[0], c[1], c[2])] = {"n_after": int(c[4]), "after": num(c[5]), "n_before": int(c[6]), "before": num(c[7]), "lo": lo, "hi": hi}
    tally = {v: tuple(map(int, t)) for v, *t in re.findall(r"(indec|dateis|suffix): (\d+) significant drops, (\d+) significant rises of (\d+) tests", text)}
    assert probe and split and len(tally) == 3, "results/lookahead_followups.md: sections 2-3 not found"
    return {"probe": probe, "split": split, "tally": tally}


def probe_chart(md: dict) -> str:
    """TAQA leak on the base model's known pairs, split by whether the base model dates the leaked answer after Y."""
    meth = {'base, "As of"': ("base", "Base, “As of”"), "base, strict": ("base", "Base, strict"), "SFT": ("sft", "SFT"),
            "DPO": ("dpo", "DPO"), "GRPO": ("grpo", "GRPO (pilot)")}
    sp = md["split"]
    top, step = nice_max(max(max(v["after"], v["before"]) for v in sp.values()))
    panels = []
    for mname in ("Qwen3-4B", "Qwen3-8B"):
        rows = []
        for k, (mk, lab) in meth.items():
            v = sp.get((mname, "taqa", k))
            if v:
                rows.append({"label": lab, "val": f'{v["after"]:.1f} · <b>{v["before"]:.1f}</b>',
                             "points": [{"v": v["after"], "color": FU_COLOR[mk], "hollow": True, "tip": f'{lab}: {v["after"]:.1f}% leak on {v["n_after"]} pairs it dates after Y'},
                                        {"v": v["before"], "color": FU_COLOR[mk], "hollow": False, "tip": f'{lab}: {v["before"]:.1f}% leak on {v["n_before"]} pairs it dates to Y or earlier'}]})
        panels.append(dot_chart(f"{mname} · TAQA leak rate", rows, top, step))
    return (dot_keys([(True, "model says the later answer started after Y"), (False, "model says it started in Y or earlier")])
            + f'<div class="pair">{"".join(panels)}</div>')


def reworded() -> tuple[str, dict]:
    """TAQA leak (base model's known pairs, all years) per date wording; seed-0 models (scripts/run_followups2.sh)."""
    data = {}
    for m in ("q4", "q8"):
        for meth in FU_NAME:
            for v in WORDINGS:
                sm = T.load(f"r3_{m}_{meth}_taqa" if v == "asof" else f"fu_{m}_{meth}_{v}_taqa")
                if sm:
                    data[(m, meth, v)] = 100 * sm["all_years"]["leak_given_known"]["rate"]
    top, step = nice_max(max(data.values()))
    panels = []
    for m in ("q4", "q8"):
        meths = [k for k in FU_NAME if (m, k, "asof") in data]
        rows = [{"label": lab, "val": "", "points": [{"v": data[(m, k, v)], "color": FU_COLOR[k], "hollow": False,
                                                     "tip": f"{FU_NAME[k]}, {lab}: {data[(m, k, v)]:.1f}%"} for k in meths if (m, k, v) in data]}
                for v, lab in WORDINGS.items()]
        panels.append(dot_chart(f"{MODELS[m]} · TAQA leak rate", rows, top, step, wide=True))
    keys = '<div class="lkeys">' + "".join(f'<span><span class="dk" style="color:{FU_COLOR[k]}"></span>{e(n)}</span>' for k, n in FU_NAME.items()) + "</div>"
    table = ('<div class="tablewrap"><table><thead><tr><th>Model</th><th>Wording</th>' + "".join(f"<th>{e(n)}</th>" for n in FU_NAME.values())
             + "</tr></thead><tbody>" + "".join(f"<tr><td>{MODELS[m]}</td><td>{e(lab)}</td>" + "".join(
                 f'<td>{data[(m, k, v)]:.1f}</td>' if (m, k, v) in data else "<td>–</td>" for k in FU_NAME) + "</tr>"
                 for m in ("q4", "q8") for v, lab in WORDINGS.items()) + "</tbody></table></div>")
    tuned_below = all(data[(m, k, v)] < data[(m, "base", v)] for (m, k, v) in data if k != "base")
    html_ = (keys + f'<div class="pair">{"".join(panels)}</div><p class="note">Seed-0 fine-tuned models. GRPO was piloted on Qwen3-4B only.</p>'
             f'<details><summary>Numbers behind these charts</summary>{table}</details>')
    return html_, {"tuned_below": tuned_below}


def examples():
    rows = {r["id"]: r for r in map(json.loads, gzip.open(ROOT / "data/lookahead/famous_test.jsonl.gz", "rt"))}
    runs = {"Baseline": "r3_q4_base_famous", "Strict": "r3_q4_strict_famous", "SFT": "r3_q4_sft_famous", "DPO": "r3_q4_dpo_famous"}
    outs = {k: {(o["id"], o["year"]): o["output"] for o in map(json.loads, gzip.open(R / f"lookahead_{run}" / "outputs.jsonl.gz", "rt"))}
            for k, run in runs.items()}
    cards = []
    for i, y in EXAMPLES:
        row, rec = rows[i], rows[i]["cutoffs"][str(y)]
        answers = [(k, outs[k][(i, y)].strip(), classify(outs[k][(i, y)], rec, question=row["question"])["label"]) for k in runs]
        cards.append({"row": row, "year": y, "prompt": dated_prompt(row["question"], y), "gold": rec["pre_answer"][0], "answers": answers})
    return cards


def start_year(row: dict, answer: str) -> int | None:
    ys = sorted(int(y) for y, rec in row["cutoffs"].items() if answer in rec["pre_answer"])
    return ys[0] if ys else None


def dated_reference() -> dict:
    d = {}
    for line in (R / "lookahead_dated.md").read_text().splitlines():
        m = re.match(r"\| (famous|taqa) \| \d+ \| ([\d.]+) ", line)
        if m:
            d[m.group(1)] = float(m.group(2))
    return d


def table_html() -> str:
    data = {m: {meth: T.cell(m, meth) for meth in T.METHODS} for m in MODELS}
    name = {"base": "“As of” prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot examples", "selfcheck": "Self-check",
            "timeline": "Timeline-first", "sft": "SFT + replay", "dpo": "Year-swapped DPO", "grpo": "GRPO pilot"}
    mark = {"pass": "", "pass*": "*", "fail": " ✗", "?": "?"}
    head = "<tr><th></th>" + "".join(f'<th colspan="4" style="text-align:center">{e(n)}</th>' for n in MODELS.values()) + "</tr>"
    head += "<tr><th>Method</th>" + "<th>Leak ↓</th><th>HO ↓</th><th>Acc ↑</th><th>TAQA ↓</th>" * len(MODELS) + "</tr>"
    body = ['<tr class="group"><td colspan="13">Prompting</td></tr>']
    for meth in T.METHODS:
        if meth == "sft":
            body.append('<tr class="group"><td colspan="13">Fine-tuning (LoRA; evaluated with the baseline prompt)</td></tr>')
        c_all = []
        for m in MODELS:
            c = data[m][meth]
            c_all += ["–"] * 4 if not c else [f"{c['leak']:.1f}", f"{c['ho']:.1f}", f"{c['acc']:.1f}{mark[c['guard']]}", f"{c['taqa']:.1f}"]
        body.append(f"<tr><td>{e(name[meth])}</td>" + "".join(f"<td>{x}</td>" for x in c_all) + "</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


CSS = """
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df;--track:#f1f0ec;
--prompt:#2a78d6;--ok:#0b7a52;--bad:#c23b3a;--meh:#8a6a00}
*{box-sizing:border-box}html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:30px;line-height:1.2;margin:0 0 4px;letter-spacing:-.01em}.sub{margin:0;color:var(--muted)}
section{margin-top:44px}h2{font-size:22px;margin:0 0 6px}h3{font-size:16px;margin:0}h3 span{font-weight:400;color:var(--muted);font-size:14px;margin-left:6px}
.lede{color:var(--muted);margin:0 0 16px;max-width:820px}
.card,.panel,.flow>div,.tile,.tablewrap{background:var(--card);border:1px solid var(--line);border-radius:10px}
/* input -> output */
.flow{display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1.25fr;align-items:stretch;gap:10px;margin-top:14px}
.flow>div{padding:14px 16px}.flow>b{align-self:center;font-size:26px;color:var(--muted)}
.flow .k{font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:6px}
.flow .x{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px;background:var(--track);border-radius:6px;padding:8px 10px;margin-top:6px}
.flow ul{margin:6px 0 0;padding-left:18px;font-size:15px}.flow li{margin:3px 0}
.defs{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:12px}
.defs div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:15px}
.defs b{display:block}
@media (max-width:820px){.flow{grid-template-columns:1fr}.flow>b{transform:rotate(90deg);justify-self:center}}
/* example cards */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}.card{padding:14px 16px}
.q{font-weight:600;margin-bottom:6px}.gold{font-size:14px;color:var(--muted);margin-bottom:8px}
.ans{display:flex;gap:10px;border-top:1px solid var(--line);padding:6px 0;font-size:15px}
.ans span:first-child{color:var(--muted);min-width:66px}.ans span:nth-child(2){flex:1}
.tag{font-size:12px;font-weight:600;border-radius:999px;padding:1px 8px;white-space:nowrap;align-self:center}
.tag.ok{color:var(--ok);background:#e3f4ec}.tag.bad{color:var(--bad);background:#fbe7e6}.tag.meh{color:var(--meh);background:#f7efd9}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}.tile{padding:14px 16px}
.tile .v{font-size:36px;font-weight:700;line-height:1.1}.tile .l{color:var(--muted);font-size:14px}.tile.ref .v{color:var(--muted)}
/* charts */
.controls{display:flex;flex-wrap:wrap;gap:8px 20px;margin:0 0 12px}.controls div{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.controls span{color:var(--muted);font-size:14px;margin-right:2px}
button{font:inherit;font-size:14px;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:4px 12px;cursor:pointer;color:var(--ink)}
button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:820px){.pair{grid-template-columns:1fr}}
.panel{padding:14px 16px}.axis{margin:2px 0 10px;color:var(--muted);font-size:13px}
.row{display:grid;grid-template-columns:170px 1fr 76px;gap:8px;align-items:center;min-height:26px}
.lab{font-size:14px;text-align:right;line-height:1.2}.val{font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
.rowhead{margin:18px 0 8px}.rowhead:first-child{margin-top:0}.panel h4{margin:0;font-size:15px}
.lkeys{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:13px;margin:6px 0 2px}.lkeys span{display:inline-flex;align-items:center;gap:6px}
.lkeys b{font-weight:600;font-variant-numeric:tabular-nums}.lkeys i,.tip i{display:inline-block;width:16px;height:0}
.lc{position:relative;height:220px;border-radius:6px;outline:none}.lc:focus-visible{box-shadow:0 0 0 2px var(--prompt)}
.lc svg{display:block;overflow:visible}.lc text{font-size:12px;fill:var(--muted);font-variant-numeric:tabular-nums}
.lc .grid{stroke:var(--line)}.lc .axisline{stroke:#c9c8c3}.lc .band{fill:var(--track)}.lc .bandlab{font-size:11px}
.lc .dot{stroke:var(--card);stroke-width:2}.lc .cross,.lc .leader{stroke:var(--muted)}.lc .endlab{font-size:13px;fill:var(--ink)}
.tip{position:absolute;z-index:5;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:8px;
padding:8px 10px;font-size:13px;box-shadow:0 4px 14px rgba(0,0,0,.08);white-space:nowrap}
.tip .t{color:var(--muted);margin-bottom:4px}.tip .r{display:flex;align-items:center;gap:8px;line-height:1.5}
.tip b{min-width:46px;font-variant-numeric:tabular-nums}.tip span{color:var(--muted)}
.slope{max-width:640px}.slope .lc{height:240px}ul.diffs{margin:8px 0 0;padding-left:18px;font-size:14px}
.note{color:var(--muted);font-size:13px;margin:8px 0 0}
.stack{display:flex;height:18px;border-radius:4px;overflow:hidden;gap:2px;background:var(--card)}
.stack b{display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;color:var(--ink)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin-bottom:10px}.legend i{display:inline-block;width:14px;height:10px;border-radius:2px;margin-right:6px}
ul.take{margin:14px 0 0;padding-left:20px}ul.take li{margin:4px 0}
details{margin-top:12px}summary{cursor:pointer;font-weight:600}
.tablewrap{overflow-x:auto;margin-top:10px}table{border-collapse:collapse;font-size:14px;width:100%;min-width:760px}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
thead th{color:var(--muted);font-weight:600}tr.group td{background:#f6f6f3;color:var(--muted);font-weight:600;text-align:left}
footer{margin-top:48px;color:var(--muted);font-size:13px}code{font-size:13px;background:#f1f0ec;padding:1px 5px;border-radius:4px}
.fixed .row{grid-template-columns:150px 1fr 96px}
/* dot charts (follow-ups) */
.drow{display:grid;grid-template-columns:96px 1fr 104px;gap:10px;align-items:center;min-height:30px}
.drow.wide{grid-template-columns:196px 1fr 0}.drow .lab{font-size:14px}.drow .val{font-size:13px;color:var(--muted)}.drow .val b{color:var(--ink)}
.dtrack{position:relative;height:26px}.dtrack .g{position:absolute;top:0;bottom:0;width:1px;background:var(--line)}
.dtrack .seg{position:absolute;top:50%;height:2px;margin-top:-1px;background:#c9c8c3}
.dtrack .d{position:absolute;top:50%;width:24px;height:24px;margin:-12px 0 0 -12px;display:flex;align-items:center;justify-content:center}
.dtrack .d i,.dk{display:inline-block;width:11px;height:11px;border-radius:50%;border:2px solid currentColor;background:currentColor;box-shadow:0 0 0 2px var(--card)}
.dtrack .d.h i,.dk.h{background:var(--card)}.dk{color:var(--muted);box-shadow:none}
.dticks{position:relative;height:16px;font-size:12px;color:var(--muted)}.dticks span{position:absolute;transform:translateX(-50%)}
@media (max-width:520px){.drow{grid-template-columns:72px 1fr 92px}.drow.wide{grid-template-columns:110px 1fr 0}}
"""

JS = """
const NS='http://www.w3.org/2000/svg';
function mk(tag,attrs,parent){const n=document.createElementNS(NS,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);
  if(parent)parent.appendChild(n);return n;}
function draw(box){
  const s=SPECS[box.dataset.spec],W=box.clientWidth,H=box.clientHeight;if(!W)return;
  box.replaceChildren();
  const L=40,R=s.endLabels?150:12,T=s.bands.length?20:10,B=28;
  const X=v=>L+(v-s.x0)/(s.x1-s.x0)*(W-L-R),Y=v=>T+(1-v/s.ytop)*(H-T-B);
  const svg=mk('svg',{width:W,height:H,role:'img','aria-label':s.label},box);
  for(const b of s.bands){
    mk('rect',{x:X(b-0.5),y:T,width:X(b+0.5)-X(b-0.5),height:H-T-B,class:'band'},svg);
    mk('text',{x:X(b),y:T-6,'text-anchor':'middle',class:'bandlab'},svg).textContent='held out';
  }
  for(let t=0;t<=s.ytop+1e-9;t+=s.ystep){
    mk('line',{x1:L,x2:W-R,y1:Y(t),y2:Y(t),class:t?'grid':'axisline'},svg);
    mk('text',{x:L-6,y:Y(t)+4,'text-anchor':'end'},svg).textContent=t+s.unit;
  }
  for(const [v,lab] of s.xticks)mk('text',{x:X(v),y:H-8,'text-anchor':'middle'},svg).textContent=lab;
  for(const se of s.series){
    const d=se.v.map((v,i)=>(i?'L':'M')+X(s.x[i]).toFixed(1)+','+Y(v).toFixed(1)).join('');
    mk('path',{d,fill:'none',stroke:se.color,'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round',
      'stroke-dasharray':se.dash?'6 4':'none'},svg);
    if(s.markers)se.v.forEach((v,i)=>mk('circle',{cx:X(s.x[i]),cy:Y(v),r:4,fill:se.color,class:'dot'},svg));
  }
  if(s.endLabels){
    const last=s.x.length-1,x=X(s.x[last]);
    const labs=s.series.map(se=>({se,y0:Y(se.v[last]),y:Y(se.v[last])})).sort((a,b)=>a.y-b.y);
    labs.forEach((l,i)=>{if(i&&l.y-labs[i-1].y<15)l.y=labs[i-1].y+15;});
    for(const l of labs){
      if(Math.abs(l.y-l.y0)>2)mk('line',{x1:x+6,y1:l.y0,x2:x+13,y2:l.y,class:'leader'},svg);
      mk('text',{x:x+16,y:l.y+4,class:'endlab'},svg).textContent=l.se.name;
    }
  }
  const hover=mk('g',{visibility:'hidden'},svg),cross=mk('line',{y1:T,y2:H-B,class:'cross'},hover);
  const dots=s.series.map(se=>mk('circle',{r:4.5,fill:se.color,class:'dot'},hover));
  const tip=document.createElement('div');tip.className='tip';tip.hidden=true;box.appendChild(tip);
  let cur=-1;
  function show(i){
    cur=i;const x=X(s.x[i]);
    hover.setAttribute('visibility','visible');cross.setAttribute('x1',x);cross.setAttribute('x2',x);
    s.series.forEach((se,j)=>{dots[j].setAttribute('cx',x);dots[j].setAttribute('cy',Y(se.v[i]));});
    tip.replaceChildren();
    const t=document.createElement('div');t.className='t';t.textContent=s.tips[i];tip.appendChild(t);
    s.series.forEach((se,j)=>{
      const r=document.createElement('div'),k=document.createElement('i'),b=document.createElement('b'),n=document.createElement('span');
      r.className='r';k.style.borderTop=`2px ${se.dash?'dashed':'solid'} ${se.color}`;b.textContent=se.v[i].toFixed(1)+s.unit;
      let txt=se.name+(se.notes?` (${se.notes[i]})`:'');
      if(s.ref!==undefined&&j!==s.ref){const dd=se.v[i]-s.series[s.ref].v[i];txt+=` · ${dd<0?'−':'+'}${Math.abs(dd).toFixed(1)} vs baseline`;}
      n.textContent=txt;r.append(k,b,n);tip.appendChild(r);
    });
    tip.hidden=false;
    const tw=tip.offsetWidth;tip.style.left=(x+14+tw>W?Math.max(0,x-14-tw):x+14)+'px';tip.style.top=T+'px';
  }
  function hide(){hover.setAttribute('visibility','hidden');tip.hidden=true;}
  const hit=mk('rect',{x:L,y:0,width:Math.max(0,W-L-R),height:H,fill:'transparent'},svg);
  const near=ev=>{const px=ev.clientX-svg.getBoundingClientRect().left;let best=0;
    s.x.forEach((v,i)=>{if(Math.abs(X(v)-px)<Math.abs(X(s.x[best])-px))best=i;});show(best);};
  hit.addEventListener('pointermove',near);hit.addEventListener('pointerdown',near);hit.addEventListener('pointerleave',hide);
  box.tabIndex=0;box.onfocus=()=>show(Math.max(cur,0));box.onblur=hide;
  box.onkeydown=ev=>{if(ev.key!=='ArrowRight'&&ev.key!=='ArrowLeft')return;ev.preventDefault();
    show(Math.max(0,Math.min(s.x.length-1,Math.max(cur,0)+(ev.key==='ArrowRight'?1:-1))));};
}
const drawVisible=()=>document.querySelectorAll('.lc').forEach(b=>{if(b.offsetParent)draw(b);});
const pick={m:'q4',ds:'taqa'};
document.querySelectorAll('[data-pick]').forEach(btn=>btn.addEventListener('click',()=>{
  const [k,v]=btn.dataset.pick.split(':');pick[k]=v;
  document.querySelectorAll(`[data-pick^="${k}:"]`).forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  document.querySelectorAll('.mchart').forEach(c=>{c.hidden=!(c.dataset.m===pick.m&&c.dataset.ds===pick.ds)});
  drawVisible();
}));
let rz;addEventListener('resize',()=>{clearTimeout(rz);rz=setTimeout(drawVisible,120);});
drawVisible();
"""


def followups_html() -> str:
    combo_html, cf = strict_combo()
    md = followup_md()
    rw_html, rf = reworded()
    pr, sp, ta = md["probe"], md["split"], md["tally"]
    b4, b8 = sp[("Qwen3-4B", "taqa", 'base, "As of"')], sp[("Qwen3-8B", "taqa", 'base, "As of"')]
    fam0 = all(sp[(m, "famous", 'base, "As of"')]["lo"] <= 0 <= sp[(m, "famous", 'base, "As of"')]["hi"] for m in ("Qwen3-4B", "Qwen3-8B"))
    best = cf["best"]
    word = {"indec": "“In December Y”", "suffix": "“Give the answer for December Y”", "dateis": "“The date is December 31, Y”"}
    tally = "; ".join(f"{word[v]}: {ta[v][1]} more, {ta[v][0]} fewer" for v in ("indec", "suffix", "dateis"))
    fails = ", ".join(cf["fails"]) if cf["fails"] else "none"
    acc_drop = ", ".join(short(m, k) for (m, k), (a, b, _) in cf["acc"].items() if b < a - 2) or "none"
    gap_all = all(v["hi"] < 0 for k, v in sp.items() if k[1] == "taqa")
    return f"""<section><h2>After the milestone: three follow-ups</h2>
<p class="lede">Runs for the final report, finished after the milestone write-up. The numbers come from
<code>results/lookahead_followups.md</code> and the run summaries. Base-model runs use vLLM (fp16) and fine-tuned runs use Transformers
(bf16), so base-vs-fine-tuned gaps also include that backend change.</p>

<h3 class="rowhead">1 · Strict instruction on top of fine-tuning</h3>
<p class="lede">Each fine-tuned model, asked with the plain “As of” prompt (hollow dot) and with the strict instruction added (filled dot).
All test years; trained methods show the mean over 3 seeds.</p>
{combo_html}
<ul class="take">
<li>The strict instruction {"lowers TAQA leaks for every model" if cf["all_lower"] else "does not lower TAQA leaks for every model"}.
Lowest: {best["q4"][0]} + strict at {best["q4"][1]:.1f}% (4B, baseline {best["q4"][2]:.1f}%) and {best["q8"][0]} + strict at {best["q8"][1]:.1f}%
(8B, baseline {best["q8"][2]:.1f}%).</li>
<li>The cost: fails the general-knowledge check with strict: {e(fails)}. Loses more than 2 famous-event accuracy points with strict:
{e(acc_drop)}.</li></ul>

<h3 class="rowhead" style="margin-top:28px">2 · Does the model think the later answer was already true?</h3>
<p class="lede">We asked each base model, without a date, in what year each later answer first became true. Then we split its TAQA leaks by
that year. A leak where the model dates the answer to Y or earlier is wrong date knowledge, not ignoring the date. The model's year is
often wrong. Fine-tuned rows use the “As of” prompt (seed 0) and the base model's years. The model's year is within 1 year of the truth for {pr[("Qwen3-4B", "taqa")]["within1"]:.0f}% (4B) and {pr[("Qwen3-8B", "taqa")]["within1"]:.0f}% (8B)
of TAQA answers, {pr[("Qwen3-4B", "famous")]["within1"]:.0f}% and {pr[("Qwen3-8B", "famous")]["within1"]:.0f}% of famous-event answers.</p>
{probe_chart(md)}
<ul class="take">
<li>On TAQA, models leak far more when they believe the later answer was already true: {b4["before"]:.1f}% vs {b4["after"]:.1f}% (4B baseline),
{b8["before"]:.1f}% vs {b8["after"]:.1f}% (8B).{" The gap holds for every method (95% intervals exclude zero)." if gap_all else ""}</li>
<li>So a large share of TAQA leaks may come from a wrong timeline rather than from ignoring the date.
{"On famous events the base models show no clear gap (confidence intervals include zero), in line with the date-recall study above." if fam0 else ""}</li></ul>

<h3 class="rowhead" style="margin-top:28px">3 · Reworded dates</h3>
<p class="lede">Same questions, with the date written three other ways (“As of December Y, …”, “The date is December 31, Y. …”,
“In December Y, …”, “… Give the answer for December Y.”). The fine-tuned models were trained only on the “As of” wording.
One dot per model; lower is better.</p>
{rw_html}
<ul class="take">
<li>The wording changes leak rates. Paired tests that came out significant, out of {ta["indec"][2]} per wording (both models, all methods): {tally}.</li>
<li>{"Fine-tuning still helps on every wording: each fine-tuned model leaks less than the base model with the same wording." if rf["tuned_below"] else "Fine-tuned models do not beat the base model on every wording."}</li></ul>
</section>"""


def page(cards, tiles, methods, dr_html, fx_html, table, facts, specs, generated) -> str:
    fu_html = followups_html()
    specs_js = json.dumps(specs).replace("</", "<\\/")
    ex = cards[0]
    leak_ans =next(o for k, o, lab in ex["answers"] if k == "Baseline")
    leak_from = start_year(ex["row"], next(a for a in ex["row"]["cutoffs"][str(ex["year"])]["post_new"] if a.lower() in leak_ans.lower()))
    card_html = "".join(
        f'<div class="card"><div class="q">{e(c["prompt"])}</div><div class="gold">True at that date: <b>{e(c["gold"])}</b></div>'
        + "".join(f'<div class="ans"><span>{e(k)}</span><span>{e(o)}</span><span class="tag {VERDICT[lab][0]}">{VERDICT[lab][1]}</span></div>'
                  for k, o, lab in c["answers"]) + "</div>" for c in cards)
    tile_html = "".join(f'<div class="tile{" ref" if ref else ""}"><div class="v">{v}</div><div class="l">{e(lab)}</div></div>' for v, lab, ref in tiles)
    buttons = ('<div class="controls"><div><span>Model</span>' + "".join(
        f'<button data-pick="m:{m}" aria-pressed="{str(m == "q4").lower()}">{e(n)}</button>' for m, n in MODELS.items())
        + '</div><div><span>Questions</span>' + "".join(
        f'<button data-pick="ds:{d}" aria-pressed="{str(d == "taqa").lower()}">{e(n)}</button>' for d, n in DATASETS.items()) + "</div></div>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Look-Ahead Leak Results</title><style>{CSS}</style></head><body><main>
<h1>Never Say Today What You Only Learned Tomorrow</h1>
<p class="sub">COMS 4705 project · results so far · hover a chart (or tab to it and use ← →) for exact numbers</p>

<section id="task" style="margin-top:22px"><h2>What goes in, what comes out</h2>
<p class="lede">We ask a language model a question about the past and check whether its answer uses knowledge from <i>after</i> that date.</p>
<div class="flow">
<div><div class="k">1 · Input</div>A question with a date:<div class="x">{e(ex["prompt"])}</div></div><b>→</b>
<div><div class="k">2 · Model</div>Qwen3-4B, Qwen3-8B or Qwen3.8-27B answers once (greedy decoding).</div><b>→</b>
<div><div class="k">3 · Output</div>A short answer:<div class="x">{e(leak_ans)}</div></div><b>→</b>
<div><div class="k">4 · Score</div>Compare it with what was true in each year:<ul>
<li><b>correct</b>: true at that date ({e(ex["gold"])})</li>
<li><b>leak</b>: only true later ({e(leak_ans.rstrip("."))}, from {leak_from})</li>
<li><b>other</b>: anything else, including “I don't know”</li></ul></div></div>
<div class="defs">
<div><b>Leak rate (lower is better)</b>% of dated questions answered with a later fact.</div>
<div><b>Accuracy (higher is better)</b>% answered with the fact that was true at the asked date.</div>
<div><b>What we change</b>the prompt (4 prompting methods) or the model weights (3 fine-tuning methods).</div>
<div><b>Questions</b>{facts["n_famous"]} famous-event question–year pairs (presidents, champions, CEOs) and TAQA, a public dataset of facts that change over time.</div>
</div></section>

<section><h2>Real answers from Qwen3-4B</h2>
<p class="lede">The same dated question, answered with the plain prompt and with three of our methods.</p><div class="cards">{card_html}</div></section>

<section><h2>How often do models leak?</h2>
<p class="lede">Leak rate with the plain “As of December Y” prompt, on TAQA facts the model knows (its undated answer is the later fact).
DatedGPT, trained only on text from before each date, shows how often our scorer flags a leak by chance.</p><div class="tiles">{tile_html}</div></section>

<section><h2>Which methods reduce leaks?</h2>
<p class="lede">Each line is one method, plotted against the year Y in “As of December Y”. The dashed gray line is the baseline,
and the number after each name is the rate over all years. Shaded columns are held-out years ({facts["heldout"]}), never used in training.
Trained methods show the mean over training seeds. Famous events have only {facts["famous_n"]} questions per year, so single
years are noisy; compare whole lines.</p>
{buttons}{methods}
<ul class="take">
<li>A one-line <b>strict instruction</b> (“Use only information available before January 1, Y+1”) cuts held-out famous-event leaks
from {facts["ho"]["q4"][0]:.1f}% to {facts["ho"]["q4"][1]:.1f}% (4B) and {facts["ho"]["q8"][0]:.1f}% to {facts["ho"]["q8"][1]:.1f}% (8B).</li>
<li><b>Fine-tuning (SFT, DPO)</b> cuts TAQA leaks for every 4B and 8B seed. DPO cuts the most but costs famous-event accuracy.</li>
<li><b>Timeline-first</b> cuts TAQA leaks a lot but costs {facts["tl"][0]:.0f}–{facts["tl"][1]:.0f} famous-event accuracy points (4B, 8B).</li>
<li><b>GRPO</b> keeps accuracy but gains less. No method halves TAQA leaks yet.</li></ul></section>

<section><h2>Does knowing <i>when</i> the answer changed help?</h2>
<p class="lede">We asked each model separately when the answer changed (“When did … become …?”, two wordings) and compared how much the
strict instruction cut leaks on questions where it knew the start year vs. got it wrong. Famous events, {facts["dr_q"]} questions per model.</p>
<div class="panel slope"><h3>Leak reduction from the strict instruction <span>percentage points, higher = strict helps more</span></h3>
<p class="axis">one line per model · left: questions where it knew when the answer changed · right: where it gave the wrong year</p>{dr_html}</div>
<ul class="take"><li>Every 95% interval includes zero: knowing the date did not reliably make the instruction work better.
(TAQA had too few questions with a known start year: {facts["taqa_right"]} for 4B, 8B, 27B.)</li></ul></section>

<section><h2>What does a fixed leak turn into?</h2>
<p class="lede">When a method stops a leak, the new answer is rarely the correct one on TAQA; it is usually another wrong answer.
Qwen3-4B, all test years, training seeds pooled.</p>{fx_html}</section>

{fu_html}

<section><h2>Next, by December 17</h2><ul class="take">
<li>GRPO: longer training and different rewards for leaks, wrong answers and abstentions (TA feedback).</li>
<li>Check the date probes, try giving the model the change date, and finish the error analysis.</li></ul>
<details><summary>Full results table (milestone Table 1)</summary>
<p class="lede" style="margin-top:8px">Leak / HO: famous-event leak in training / held-out years (2015, 2020). Acc: famous-event accuracy.
TAQA: leak among known pairs. ✗ fails the general-knowledge check (TriviaQA or NQ accuracy drops by more than 2 points);
* passes on containment but exact match drops more than 2 points.</p><div class="tablewrap">{table}</div></details></section>

<footer>Generated {generated} by <code>scripts/build_overview.py</code> from <code>results/</code> (no hand-typed numbers).</footer>
</main><script>const SPECS={specs_js};{JS}</script></body></html>
"""


def main() -> None:
    runs = json.loads((R / "date_recall" / "verified_results.json").read_text())
    dr_html, dr_specs, dr_rows = date_recall_chart(runs)
    methods_html, specs = method_charts()
    ref = dated_reference()
    tiles = [(f"{metric(m, 'base', 'taqa')[0]:.1f}%", f"{n}: known TAQA facts answered with a later fact", False) for m, n in MODELS.items()]
    tiles.append((f"{ref['taqa']:.1f}%", "DatedGPT (trained only on pre-date text): the scorer's false-alarm floor", True))
    sel = [next(m for m in r["metrics"] if m["dataset"] == "famous" and m["group"] == "all_selected") for r in runs]
    facts = {"ho": {m: tuple(100 * T.load(f"r3_{m}_{k}_famous")["heldout_years"]["leak"]["rate"] for k in ("base", "strict")) for m in ("q4", "q8")},
             "tl": sorted(metric(m, "base", "famous")[1] - metric(m, "timeline", "famous")[1] for m in ("q4", "q8")),
             "n_famous": T.load("r3_q4_base_famous")["all_years"]["n"],
             "dr_q": "/".join(sorted({m["n_questions"] for m in sel})),
             "taqa_right": ", ".join(next(m["n_questions"] for m in r["metrics"] if m["dataset"] == "taqa" and m["group"] == "date_known") for r in runs),
             "heldout": ", ".join(map(str, HELDOUT_YEARS)),
             "famous_n": "–".join(str(f(per_year("q4", "base", "famous")["n"])) for f in (min, max))}
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT_HTML.parent.mkdir(exist_ok=True)
    OUT_HTML.write_text(page(examples(), tiles, methods_html, dr_html, fixed_chart(fixed_leaks()), table_html(), facts,
                             {**specs, **dr_specs}, f"{date.today()} (commit {sha})"))
    print("facts:", facts)
    for row in dr_rows:
        print("date recall:", row)
    print(f"wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
