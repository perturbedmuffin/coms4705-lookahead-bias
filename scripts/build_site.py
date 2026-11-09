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
           ("selfcheck", "Self-check"), ("timeline", "Timeline-first"), ("sft", "LoRA SFT + replay"), ("dpo", "Year-swapped DPO")]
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
th:first-child,td:first-child{text-align:left}th{color:#52514e;font-weight:600}.no{color:#d03b3b}.ok{color:#0ca30c}svg text{font:12px system-ui,sans-serif}"""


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


def results() -> str:
    parts = []
    for m, name in MODELS:
        plain = load(R / f"lookahead_r3_{m}_plain_guard" / "summary.json")
        rows = []
        for meth, label in METHODS:
            fa = load(R / f"lookahead_r3_{m}_{meth}_famous" / "summary.json")
            if not fa:
                continue
            ta = load(R / f"lookahead_r3_{m}_{meth}_taqa" / "summary.json")
            g = load(R / f"lookahead_r3_{m}_{meth}_guard" / "summary.json")
            a = fa["all_years"]
            rc = fa.get("recent_control")
            tq = ta["all_years"]["leak_given_known"]["rate"] if ta and ta["all_years"]["leak_given_known"]["rate"] is not None else None
            if g and plain:
                d = [100 * (g[s]["contains"] - plain[s]["contains"]) for s in ("triviaqa", "nq")]
                guard = f'<span class="{"ok" if min(d) >= -2 else "no"}">{d[0]:+.1f} / {d[1]:+.1f}</span>'
            else:
                guard = "–"
            f = lambda x: "–" if x is None else f"{100 * x:.1f}"
            rows.append(f"<tr><td>{label}</td><td>{f(a['leak']['rate'])}</td><td>{f(fa['heldout_years']['leak']['rate'])}</td>"
                        f"<td>{f(a['pre']['rate'])}</td><td>{f(rc['correct']) if rc else '–'}</td><td>{f(tq)}</td><td>{guard}</td></tr>")
        if rows:
            parts.append(f"<h3 style='font-size:14px;margin:12px 0 2px'>{name}</h3><table><tr><th>Method</th><th>Leak ↓</th>"
                         "<th>Leak, held-out yrs ↓</th><th>Year-Y acc ↑</th><th>Recent correct ↑</th><th>TAQA leak ↓</th>"
                         "<th>TriviaQA / NQ Δ</th></tr>" + "".join(rows) + "</table>")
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
<p class="m">Famous events unless marked; %. Guardrail Δ in points (red = fails ≤ 2). {html.escape(floor_txt)}</p>
{results()}
<p class="m">Details: <code>Project_context/</code> · tables: <code>results/lookahead_round3.md</code></p>"""
    out = R / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>Look-ahead bias</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
