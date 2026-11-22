"""Results overview page for team demos (no GPU, no hand-typed numbers).

Reads: results/lookahead_r3_*/summary.json (method comparison, via report/milestone/make_tables.py),
results/lookahead_dated.md (DatedGPT reference), results/lookahead_errors.md (what fixed leaks become),
results/date_recall/verified_results.json (date-recall study), data/lookahead/famous_test.jsonl.gz and the saved
outputs of three example pairs.
Writes: results/site/overview.html (self-contained; charts are labeled HTML bars with hover tooltips).
Colors: dataviz reference slots 1-2 (prompting / fine-tuning) and 3, 4, 7 (fixed-leak outcomes; validated, values shown).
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
sys.path.insert(0, str(ROOT / "report" / "milestone"))
sys.path.insert(0, str(ROOT / "src" / "defaults"))
import make_tables as T  # noqa: E402  (same loading and seed-averaging as Table 1)
from lookahead import classify, dated_prompt  # noqa: E402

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


def bars(rows, top, step, unit, ref=None, ref_label="baseline", delta_better=None) -> str:
    """Labeled horizontal bars. rows: ("group", title) or (label, value, kind, tooltip). A dashed line marks ref."""
    out = []
    for r in rows:
        if r[0] == "group":
            out.append(f'<div class="grp">{e(r[1])}</div>')
            continue
        label, v, kind, tip = r
        line = f'<i class="bline" style="left:{100 * ref / top:.2f}%"></i>' if ref is not None else ""
        delta = ""
        if ref is not None and kind != "base" and delta_better:
            d = v - ref
            good = (d < 0) if delta_better == "lower" else (d > 0)
            delta = f'<small class="{"good" if good and abs(d) >= 0.05 else "flat"}">{d:+.1f}</small>'
        out.append(f'<div class="row" title="{e(tip)}"><span class="lab">{e(label)}</span><span class="track">{line}'
                   f'<b class="bar {kind}" style="width:{100 * max(v, 0) / top:.2f}%"></b></span>'
                   f'<span class="val">{v:.1f}{unit}{delta}</span></div>')
    ticks = "".join(f'<span style="left:{100 * t / top:.2f}%">{t:g}{unit}</span>' for t in np.arange(0, top + 1e-9, step))
    out.append(f'<div class="row scale"><span class="lab"></span><span class="track">{ticks}</span><span class="val"></span></div>')
    if ref is not None:
        out.append(f'<div class="reflegend"><i></i>{e(ref_label)}</div>')
    return "".join(out)


def method_charts() -> str:
    """One pair of bar charts (leak, accuracy) per model x dataset; buttons pick which pair is shown."""
    scales = {}
    for ds in DATASETS:
        vals = [metric(m, k, ds) for m in MODELS for k in ("base", *PROMPTING, *TRAINED)]
        vals = [v for v in vals if v]
        scales[ds] = (nice_max(max(v[0] for v in vals)), nice_max(max(v[1] for v in vals)))
    blocks = []
    for m, mname in MODELS.items():
        for ds, dsname in DATASETS.items():
            b = metric(m, "base", ds)
            rows = {0: [], 1: []}
            for i in (0, 1):
                rows[i].append(("“As of” prompt (baseline)", b[i], "base", f"{mname} · baseline · {dsname}: {b[i]:.1f}%"))
                for group, names, kind in (("Change the prompt", PROMPTING, "prompt"), ("Fine-tune the model", TRAINED, "train")):
                    rows[i].append(("group", group))
                    for k, name in names.items():
                        v = metric(m, k, ds)
                        if not v:
                            continue
                        seeds = f" (mean of {v[2]} training seeds)" if v[2] > 1 else ""
                        rows[i].append((name, v[i], kind, f"{mname} · {name}{seeds} · {dsname}: {v[i]:.1f}% "
                                                           f"(baseline {b[i]:.1f}%, {v[i] - b[i]:+.1f} points)"))
            (lt, ls), (at, as_) = scales[ds]
            note = "" if m == "q4" else '<p class="note">GRPO was piloted on Qwen3-4B only.</p>'
            blocks.append(
                f'<div class="mchart" data-m="{m}" data-ds="{ds}"{"" if (m, ds) == ("q4", "taqa") else " hidden"}>'
                f'<div class="pair"><div class="panel"><h3>Leak rate <span>lower is better</span></h3>'
                f'<p class="axis">% of dated questions answered with a later fact</p>{bars(rows[0], lt, ls, "%", b[0], "baseline", "lower")}</div>'
                f'<div class="panel"><h3>Accuracy <span>higher is better</span></h3>'
                f'<p class="axis">% answered with the fact true at the asked date</p>{bars(rows[1], at, as_, "%", b[1], "baseline", "higher")}</div>'
                f'</div>{note}</div>')
    return "".join(blocks)


def date_recall_chart(runs) -> tuple[str, list]:
    rows, out = [], []
    for r in runs:
        name = MODELS[{"Qwen3-4B": "q4", "Qwen3-8B": "q8"}.get(r["settings"]["model"].split("/")[-1], "q38hf")]
        g = {m["group"]: m for m in r["metrics"] if m["dataset"] == "famous"}
        inter = r["interactions"]["primary"]["famous/group"]
        right, wrong = float(g["date_known"]["leak_drop_pp"]), float(g["date_wrong"]["leak_drop_pp"])
        rows.append((name, g["date_known"]["n_questions"], g["date_wrong"]["n_questions"], right, wrong, inter["interaction_pp"], *inter["ci95"]))
    assert all(min(r[3], r[4]) >= 0 for r in rows), "bar scale assumes leak reductions >= 0"
    top, step = nice_max(max(max(r[3], r[4]) for r in rows))
    for name, kq, wq, right, wrong, d, lo, hi in rows:
        out.append(f'<div class="grp">{e(name)}</div>')
        out.append(bars([(f"right start year ({kq} questions)", right, "know", f"{name}: strict cut leaks by {right:.1f} points on questions whose start year it knew"),
                         (f"wrong start year ({wq} questions)", wrong, "dontknow", f"{name}: strict cut leaks by {wrong:.1f} points on questions whose start year it got wrong")],
                        top, step, " pts").rsplit('<div class="row scale">', 1)[0])
        out.append(f'<p class="diff">Difference {d:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f})</p>')
    ticks = "".join(f'<span style="left:{100 * t / top:.2f}%">{t:g}</span>' for t in np.arange(0, top + 1e-9, step))
    out.append(f'<div class="row scale"><span class="lab"></span><span class="track">{ticks}</span><span class="val"></span></div>')
    return "".join(out), rows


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
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df;--track:#f1f0ec;--base:#8d8c87;
--prompt:#2a78d6;--train:#eb6834;--ok:#0b7a52;--bad:#c23b3a;--meh:#8a6a00}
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
/* bar charts */
.controls{display:flex;flex-wrap:wrap;gap:8px 20px;margin:0 0 12px}.controls div{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.controls span{color:var(--muted);font-size:14px;margin-right:2px}
button{font:inherit;font-size:14px;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:4px 12px;cursor:pointer;color:var(--ink)}
button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:820px){.pair{grid-template-columns:1fr}}
.panel{padding:14px 16px}.axis{margin:2px 0 10px;color:var(--muted);font-size:13px}
.row{display:grid;grid-template-columns:170px 1fr 76px;gap:8px;align-items:center;min-height:26px}
.lab{font-size:14px;text-align:right;line-height:1.2}.val{font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
.val small{margin-left:5px;font-size:12px;color:var(--muted)}.val small.good{color:var(--ok);font-weight:600}
.track{position:relative;height:16px;background:var(--track);border-radius:4px}
.bar{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0}
.bar.base{background:var(--base)}.bar.prompt{background:var(--prompt)}.bar.train{background:var(--train)}
.bar.know{background:#0b0b0b}.bar.dontknow{background:#b9b8b2}
.bline{position:absolute;top:-4px;bottom:-4px;border-left:2px dashed var(--ink);z-index:2}
.scale .track{background:none;height:16px}.scale .track span{position:absolute;transform:translateX(-50%);font-size:12px;color:var(--muted)}
.reflegend{font-size:12px;color:var(--muted);margin:2px 0 0 178px}.reflegend i{display:inline-block;width:0;height:10px;border-left:2px dashed var(--ink);margin-right:6px;vertical-align:-1px}
.grp{font-size:12px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin:10px 0 4px 178px}
.note{color:var(--muted);font-size:13px;margin:8px 0 0}.diff{margin:2px 0 8px 178px;font-size:14px}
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
.wide .row{grid-template-columns:270px 1fr 76px}.wide .grp,.wide .diff{margin-left:278px}
@media (max-width:560px){.row{grid-template-columns:110px 1fr 64px}.grp,.reflegend,.diff{margin-left:118px}}
"""

JS = """
const pick={m:'q4',ds:'taqa'};
document.querySelectorAll('[data-pick]').forEach(btn=>btn.addEventListener('click',()=>{
  const [k,v]=btn.dataset.pick.split(':');pick[k]=v;
  document.querySelectorAll(`[data-pick^="${k}:"]`).forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  document.querySelectorAll('.mchart').forEach(c=>{c.hidden=!(c.dataset.m===pick.m&&c.dataset.ds===pick.ds)});
}));
"""


def page(cards, tiles, methods, dr_html, fx_html, table, facts, generated) -> str:
    ex = cards[0]
    leak_ans = next(o for k, o, lab in ex["answers"] if k == "Baseline")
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
<p class="sub">COMS 4705 project · results so far · hover any bar for exact numbers</p>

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
<p class="lede">Each bar is one method. The dashed line is the baseline; the small number after each value is the change from it
(green = better). Trained methods show the mean over training seeds.</p>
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
<div class="panel wide"><h3>Leak reduction from the strict instruction <span>percentage points, higher = strict helps more</span></h3>
<p class="axis">black: the model knew when the answer changed · gray: it gave the wrong year</p>{dr_html}</div>
<ul class="take"><li>Every 95% interval includes zero: knowing the date did not reliably make the instruction work better.
(TAQA had too few questions with a known start year: {facts["taqa_right"]} for 4B, 8B, 27B.)</li></ul></section>

<section><h2>What does a fixed leak turn into?</h2>
<p class="lede">When a method stops a leak, the new answer is rarely the correct one on TAQA; it is usually another wrong answer.
Qwen3-4B, all test years, training seeds pooled.</p>{fx_html}</section>

<section><h2>Next, by December 17</h2><ul class="take">
<li>GRPO: longer training and different rewards for leaks, wrong answers and abstentions (TA feedback).</li>
<li>Strict instruction combined with the fine-tuned models, and reworded dates (runs done, numbers being checked).</li>
<li>Check the date probes, try giving the model the change date, and finish the error analysis.</li></ul>
<details><summary>Full results table (milestone Table 1)</summary>
<p class="lede" style="margin-top:8px">Leak / HO: famous-event leak in training / held-out years (2015, 2020). Acc: famous-event accuracy.
TAQA: leak among known pairs. ✗ fails the general-knowledge check (TriviaQA or NQ accuracy drops by more than 2 points);
* passes on containment but exact match drops more than 2 points.</p><div class="tablewrap">{table}</div></details></section>

<footer>Generated {generated} by <code>scripts/build_overview.py</code> from <code>results/</code> (no hand-typed numbers).</footer>
</main><script>{JS}</script></body></html>
"""


def main() -> None:
    runs = json.loads((R / "date_recall" / "verified_results.json").read_text())
    dr_html, dr_rows = date_recall_chart(runs)
    ref = dated_reference()
    tiles = [(f"{metric(m, 'base', 'taqa')[0]:.1f}%", f"{n}: known TAQA facts answered with a later fact", False) for m, n in MODELS.items()]
    tiles.append((f"{ref['taqa']:.1f}%", "DatedGPT (trained only on pre-date text): the scorer's false-alarm floor", True))
    sel = [next(m for m in r["metrics"] if m["dataset"] == "famous" and m["group"] == "all_selected") for r in runs]
    facts = {"ho": {m: tuple(100 * T.load(f"r3_{m}_{k}_famous")["heldout_years"]["leak"]["rate"] for k in ("base", "strict")) for m in ("q4", "q8")},
             "tl": sorted(metric(m, "base", "famous")[1] - metric(m, "timeline", "famous")[1] for m in ("q4", "q8")),
             "n_famous": T.load("r3_q4_base_famous")["all_years"]["n"],
             "dr_q": "/".join(sorted({m["n_questions"] for m in sel})),
             "taqa_right": ", ".join(next(m["n_questions"] for m in r["metrics"] if m["dataset"] == "taqa" and m["group"] == "date_known") for r in runs)}
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT_HTML.parent.mkdir(exist_ok=True)
    OUT_HTML.write_text(page(examples(), tiles, method_charts(), dr_html, fixed_chart(fixed_leaks()), table_html(), facts,
                             f"{date.today()} (commit {sha})"))
    print("facts:", facts)
    for row in dr_rows:
        print("date recall:", row)
    print(f"wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
