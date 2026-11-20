"""One-page summary: system diagram, key decisions, results. Built only from saved result files.
Usage: uv run python scripts/build_site.py -> results/site/index.html
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MODELS = [("q4", "Qwen3-4B"), ("q8", "Qwen3-8B"), ("q38hf", "Qwen3.8-27B (4-bit)")]
METHODS = [("base", "Baseline (“As of” prompt)"), ("strict", "Strict instruction"), ("fewshot", "3-shot demos"),
           ("selfcheck", "Self-check"), ("timeline", "Timeline-first"), ("sft", "LoRA SFT + replay"), ("dpo", "Year-swapped DPO"),
           ("grpo", "GRPO RLVR pilot")]
DECISIONS = [
    "Explicit leaks only (implicit hindsight paused).",
    "Leak = answer first true after Y; refusing is not success.",
    "Train only on facts the model already knows.",
    "2015 and 2020 never trained on (held-out years).",
    "Test series and entities never trained on.",
    "Recent-date control catches “always answer old”.",
    "Guardrail: TriviaQA and NQ drop ≤ 2 points.",
    "Greedy decoding, thinking off, LoRA < 1% params.",
]
CSS = """body{margin:0;background:#fcfcfb;color:#0b0b0b;font:15px/1.45 system-ui,sans-serif}main{max-width:1000px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0}h2{font-size:16px;margin:26px 0 8px}.m{color:#52514e}ul{margin:0;padding-left:18px}li{margin:2px 0}
table{border-collapse:collapse;font-size:13px;margin:4px 0 14px}th,td{padding:4px 9px;border-bottom:1px solid #e4e3df;text-align:right}
th:first-child,td:first-child{text-align:left}th{color:#52514e;font-weight:600}.no{color:#d03b3b}.ok{color:#0ca30c}.em{color:#b26b00}svg text{font:12px system-ui,sans-serif}"""


def diagram() -> str:
    boxes = [  # x, y, w, h, label lines, fill
        (10, 70, 120, 50, ["TAQA", "+ famous events"], "#e8f0fb"),
        (160, 70, 130, 50, ["Split by entity", "hold out 2015, 2020"], "#e8f0fb"),
        (330, 10, 150, 50, ["Prompt methods", "(base model)"], "#fdeee6"),
        (330, 130, 150, 50, ["Known-only pairs", "→ LoRA SFT, DPO"], "#fdeee6"),
        (520, 70, 140, 50, ["Evaluate each method", "“As of Y” + recent"], "#e6f6ef"),
        (700, 10, 140, 50, ["Leak, year-Y acc,", "recent correct"], "#e6f6ef"),
        (700, 130, 140, 50, ["Guardrails: TriviaQA,", "NQ, SimpleQA"], "#e6f6ef"),
        (520, 170, 140, 40, ["DatedGPT", "no-leak floor"], "#f0efec"),
    ]
    arrows = [(130, 95, 160, 95), (290, 90, 330, 35), (290, 100, 330, 155), (480, 35, 520, 85), (480, 155, 520, 105),
              (660, 85, 700, 35), (660, 105, 700, 155), (590, 170, 590, 120)]
    out = ['<svg viewBox="0 0 850 220" width="100%" role="img" aria-label="System diagram">',
           '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#52514e"/></marker></defs>']
    for x1, y1, x2, y2 in arrows:
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#52514e" stroke-width="1.5" marker-end="url(#a)"/>')
    for x, y, w, h, lines, fill in boxes:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="#c9c8c3"/>')
        for i, t in enumerate(lines):
            out.append(f'<text x="{x + w / 2}" y="{y + h / 2 + (i - (len(lines) - 1) / 2) * 15 + 4}" text-anchor="middle">{html.escape(t)}</text>')
    return "\n".join(out + ["</svg>"])


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


PROMPT, TRAINED, BASE = "#2a78d6", "#eb6834", "#8f8e88"  # dataviz categorical slots 1-2 (validated) + neutral baseline
KIND = {"base": BASE, "sft": TRAINED, "dpo": TRAINED, "grpo": TRAINED}
SHORT = {"base": "Baseline", "strict": "Strict", "fewshot": "3-shot", "selfcheck": "Self-check", "timeline": "Timeline",
         "sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}


def bars(rows: list[tuple[str, str, float, float]]) -> str:
    """Horizontal bars: famous-event leak per method; dashed line = baseline."""
    w, h, left, top, bh = 330, 26 * len(rows) + 30, 80, 8, 18
    vmax = max(r[2] for r in rows) * 1.25
    x = lambda v: left + (w - left - 30) * v / vmax
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="Leak by method">']
    for i, (meth, label, leak, _) in enumerate(rows):
        y = top + i * 26
        c = KIND.get(meth, PROMPT)
        out.append(f'<text x="{left - 6}" y="{y + 13}" text-anchor="end" fill="#52514e">{SHORT[meth]}</text>'
                   f'<rect x="{left}" y="{y}" width="{max(x(leak) - left, 1):.1f}" height="{bh}" rx="3" fill="{c}"><title>{html.escape(label)}: {leak:.1f}% leak</title></rect>'
                   f'<text x="{x(leak) + 4:.1f}" y="{y + 13}" fill="#0b0b0b">{leak:.1f}</text>')
    base = next((r[2] for r in rows if r[0] == "base"), None)
    if base is not None:
        out.append(f'<line x1="{x(base):.1f}" y1="{top - 4}" x2="{x(base):.1f}" y2="{h - 22}" stroke="#52514e" stroke-dasharray="3 3"/>')
    out.append(f'<text x="{left}" y="{h - 6}" fill="#52514e">leak, % (dashed = baseline)</text></svg>')
    return "".join(out)


def scatter(rows: list[tuple[str, str, float, float]]) -> str:
    """Leak (lower better) vs year-Y accuracy (higher better): better methods sit bottom-right. Labels avoid each other."""
    w, h, l, t, r_, b = 470, 230, 40, 10, 80, 34
    xs, ys = [r[3] for r in rows], [r[2] for r in rows]
    x0, x1, y1 = min(xs) - 3, max(xs) + 3, max(ys) * 1.2
    px = lambda v: l + (w - l - r_) * (v - x0) / (x1 - x0)
    py = lambda v: t + (h - t - b) * (1 - v / y1)
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="Leak vs accuracy">',
           f'<line x1="{l}" y1="{h - b}" x2="{w - r_}" y2="{h - b}" stroke="#e4e3df"/><line x1="{l}" y1="{t}" x2="{l}" y2="{h - b}" stroke="#e4e3df"/>']
    placed: list[tuple[float, float, float, float]] = [(px(a) - 7, py(lk) - 7, px(a) + 7, py(lk) + 7) for _, _, lk, a in rows]
    for meth, label, leak, acc in rows:
        cx, cy, name = px(acc), py(leak), SHORT[meth]
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{KIND.get(meth, PROMPT)}" stroke="#fcfcfb" stroke-width="2">'
                   f'<title>{html.escape(label)}: leak {leak:.1f}%, year-Y acc {acc:.1f}%</title></circle>')
        tw = 7.2 * len(name) + 4
        for dx, dy, anchor in [(9, 4, "start"), (-9, 4, "end"), (-tw / 2, -11, "start"), (-tw / 2, 19, "start"), (9, -11, "start"), (9, 19, "start"), (-9, -11, "end"), (-9, 19, "end"), (9, 32, "start"), (9, -24, "start")]:
            x_left = cx + dx - (tw if anchor == "end" else 0)
            box = (x_left, cy + dy - 10, x_left + tw, cy + dy + 2)
            if not any(box[0] < p[2] and box[2] > p[0] and box[1] < p[3] and box[3] > p[1] for p in placed):
                break
        placed.append(box)
        out.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" font-size="11" fill="#52514e">{name}</text>')
    out.append(f'<text x="{l}" y="{h - 8}" fill="#52514e">year-Y accuracy, % → better</text>'
               f'<text x="12" y="{t + 10}" fill="#52514e" transform="rotate(-90 12 {t + 10})" text-anchor="end">↓ leak, %</text></svg>')
    return "".join(out)


def results() -> str:
    parts = []
    for m, name in MODELS:
        plain = load(R / f"lookahead_r3_{m}_plain_guard" / "summary.json")
        rows, pts = [], []

        def metrics(run: str):
            """One run's page metrics (percent), or None if its famous-events run has not finished."""
            fa = load(R / f"lookahead_r3_{m}_{run}_famous" / "summary.json")
            if not fa:
                return None
            ta = load(R / f"lookahead_r3_{m}_{run}_taqa" / "summary.json")
            g = load(R / f"lookahead_r3_{m}_{run}_guard" / "summary.json")
            a, rc = fa["all_years"], fa.get("recent_control")
            tq = ta["all_years"]["leak_given_known"]["rate"] if ta else None
            d = [100 * (g[s]["contains"] - plain[s]["contains"]) for s in ("triviaqa", "nq")] if g and plain else [None, None]
            e = min(100 * (g[s]["em"] - plain[s]["em"]) for s in ("triviaqa", "nq")) if g and plain else None
            pc = lambda x: None if x is None else 100 * x
            return {"leak": pc(a["leak"]["rate"]), "held": pc(fa["heldout_years"]["leak"]["rate"]), "acc": pc(a["pre"]["rate"]),
                    "recent": pc(rc["correct"]) if rc else None, "taqa": pc(tq), "tqa": d[0], "nq": d[1], "em": e}

        for meth, label in METHODS:
            runs = [r for r in (metrics(meth), metrics(f"{meth}_s1"), metrics(f"{meth}_s2")) if r]  # trained: mean over seeds
            if not runs:
                continue
            avg = lambda k: None if any(r[k] is None for r in runs) else sum(r[k] for r in runs) / len(runs)
            v = {k: avg(k) for k in runs[0]}
            if len(runs) > 1:
                label = f"{label} ({len(runs)}-seed mean)"
            f = lambda x: "–" if x is None else f"{x:.1f}"
            ok = v["tqa"] is not None and min(v["tqa"], v["nq"]) >= -2
            cls, star = ("ok", "") if ok and v["em"] >= -2 else ("em", "*") if ok else ("no", "")
            guard = "–" if v["tqa"] is None else f'<span class="{cls}">{v["tqa"]:+.1f} / {v["nq"]:+.1f}{star}</span>'
            pts.append((meth, label, v["leak"], v["acc"]))
            rows.append(f"<tr><td>{label}</td><td>{f(v['leak'])}</td><td>{f(v['held'])}</td><td>{f(v['acc'])}</td>"
                        f"<td>{f(v['recent'])}</td><td>{f(v['taqa'])}</td><td>{guard}</td></tr>")
        if rows:
            parts.append(f"<h3 style='font-size:14px;margin:12px 0 2px'>{name}</h3><table><tr><th>Method</th><th>Leak ↓</th>"
                         "<th>Leak, held-out yrs ↓</th><th>Year-Y acc ↑</th><th>Recent correct ↑</th><th>TAQA leak ↓</th>"
                         "<th>TriviaQA / NQ Δ</th></tr>" + "".join(rows) + "</table>"
                         f"<div style='display:flex;gap:24px;flex-wrap:wrap'>{bars(pts)}{scatter(pts)}</div>")
    return "".join(parts) or "<p class='m'>Running.</p>"


def main() -> None:
    dated = (R / "lookahead_dated.md").read_text().splitlines() if (R / "lookahead_dated.md").exists() else []
    floor = next((l for l in dated if l.startswith("| famous")), "")
    floor_txt = f"DatedGPT (cannot know the future) leaks {floor.split('|')[3].split('[')[0].strip()}%: the metric's false-alarm floor." if floor else ""
    body = f"""<h1>Look-ahead bias: stopping “as of” leaks</h1>
<p class="m">“As of December 2014, who is US President?” → “Joe Biden” is a leak. Goal: halve leaks, keep general knowledge.</p>
<h2>System</h2>{diagram()}
<h2>Decisions</h2><ul>{''.join(f'<li>{html.escape(d)}</li>' for d in DECISIONS)}</ul>
<h2>Results</h2>
<p class="m">Famous events unless marked; %. Guardrail Δ = change in points vs plain questions:
<span class="ok">green = passes</span> (drop ≤ 2), <span class="no">red = fails</span>; <span class="em">amber* = passes on “contains” but exact match drops &gt; 2</span>; not "improved".
Colors in charts: <span style="color:{BASE}">■ baseline</span> <span style="color:{PROMPT}">■ prompt</span> <span style="color:{TRAINED}">■ trained</span>. {html.escape(floor_txt)}</p>
{results()}
<p class="m">Details: <code>Project_context/</code> · tables: <code>results/lookahead_round3.md</code></p>"""
    out = R / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>Look-ahead bias</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
