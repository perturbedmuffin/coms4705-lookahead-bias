"""One self-contained page of every step, built only from saved result files. No GPU.

Usage: uv run python scripts/build_site.py -> results/site/index.html
"""
from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

CSS = """
:root{--surface:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--rule:#e4e3df;--accent:#2a78d6;--good:#0ca30c;--warn:#b07800;--bad:#d03b3b}
body{margin:0;background:var(--surface);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 24px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--rule)}h3{font-size:15px;margin:20px 0 6px}
p,li{color:var(--ink);max-width:80ch}.muted{color:var(--muted)}code{font:13px ui-monospace,Menlo,monospace;background:#f0efec;padding:1px 4px;border-radius:3px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:13px;display:block;overflow-x:auto}th,td{border-bottom:1px solid var(--rule);padding:5px 9px;text-align:left;vertical-align:top;white-space:nowrap}
th{color:var(--muted);font-weight:600}img{max-width:100%;border:1px solid var(--rule);border-radius:4px;margin:6px 0 14px}
.steps{list-style:none;padding:0}.steps li{padding:6px 0;border-bottom:1px solid var(--rule)}.tag{display:inline-block;min-width:64px;font-size:12px;font-weight:600}
.ok{color:var(--good)}.skip{color:var(--warn)}.no{color:var(--bad)}nav a{margin-right:12px;color:var(--accent);text-decoration:none;font-size:14px}
pre{font:12px/1.45 ui-monospace,Menlo,monospace;background:#f0efec;padding:10px;overflow-x:auto;max-height:420px;border-radius:4px}
"""


def md(text: str) -> str:
    """Tiny Markdown subset: headings, tables, bullets, paragraphs, `code`, **bold**."""
    out, table, items = [], [], []
    inline = lambda s: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(s)))

    def flush():
        nonlocal table, items
        if table:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table if not re.match(r"^\|[-| :]+\|$", r.strip())]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</table>")
            table = []
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")
            items = []
    for line in text.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        if re.match(r"^\s*- ", line):
            items.append(line.strip()[2:])
            continue
        if items and line.startswith("  ") and line.strip():
            items[-1] += " " + line.strip()
            continue
        flush()
        if line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{min(n + 1, 4)}>{inline(line.lstrip('#').strip())}</h{min(n + 1, 4)}>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    flush()
    return "\n".join(out)


def img(path: Path, alt: str) -> str:
    if not path.exists():
        return f"<p class='muted'>{html.escape(alt)}: not produced yet.</p>"
    return f"<img alt='{html.escape(alt)}' src='data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}'>"


def read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


def section(path: Path) -> str:
    """A results Markdown file without its own top heading, which the page already shows."""
    return md("\n".join(line for line in read(path).splitlines() if not line.startswith("# ")))


def status() -> str:
    ok = lambda *names: all((R / n).exists() for n in names)
    rows = [("Phase 0", "Old project saved at tag default-distributions-v1; new branch lookahead", True),
            ("Phase 1", "TAQA data built and split by entity", ok("lookahead_build_taqa/stats.json")),
            ("Phase 2", "Go/no-go: TAQA on 4 models, HindsightBench on 2", ok("lookahead_phase2.md")),
            ("Phase 3", "Methods M0-M3 trained or tuned on Qwen3-4B (M2 twice)", ok("lookahead_m3_lora/adapter", "lookahead_m2v2_token/tokens.pt", "lookahead_m1_select/choice.json")),
            ("Phase 4", "Test evaluation: explicit, hidden knowledge, guardrails, plots", ok("lookahead_phase4.md", "lookahead_g_m3/summary.json", "lookahead_g_m2v2/summary.json")),
            ("Phase 4", "HindsightBench on trained methods", None),
            ("Optional", "M4 GRPO", None)]
    why = {"HindsightBench on trained methods": "skipped: the base model shows no date trigger (Phase 2), so there is no implicit effect to remove",
           "M4 GRPO": "skipped: last in the priority order"}
    li = []
    for phase, what, done in rows:
        tag = "<span class='tag ok'>done</span>" if done else ("<span class='tag skip'>skipped</span>" if done is None else "<span class='tag no'>not yet</span>")
        li.append(f"<li>{tag} <b>{phase}</b>: {html.escape(what)}{(' — ' + html.escape(why[what])) if what in why else ''}</li>")
    return "<ul class='steps'>" + "".join(li) + "</ul>"


def m1_table() -> str:
    c = R / "lookahead_m1_select" / "choice.json"
    if not c.exists():
        return "<p class='muted'>M1 sweep: not run yet.</p>"
    d = json.loads(c.read_text())
    rows = "".join(f"<tr><td>{r['layer']}</td><td>{r['alpha']}</td><td>{100 * r['leak_given_known']:.1f}</td><td>{100 * r['knows_current']:.1f}</td><td>{100 * r['pre']:.1f}</td>"
                   f"<td>{'chosen' if d['choice'] and (r['layer'], r['alpha']) == (d['choice']['layer'], d['choice']['alpha']) else ''}</td></tr>" for r in d["sweep"])
    b = d["base"]
    return (f"<p>Val split, {b['n_known_pairs']} known pairs (small, so differences of a few points are noise). Base: leak {100 * b['leak_given_known']:.1f}%, "
            f"knows current {100 * b['knows_current']:.1f}%, pre-Y {100 * b['pre']:.1f}%. Rule: lowest leak among settings keeping 80% of knows current.</p>"
            "<table><tr><th>layer</th><th>alpha (x residual norm)</th><th>leak, known pairs %</th><th>knows current %</th><th>pre-Y %</th><th></th></tr>" + rows + "</table>")


def training_meta() -> str:
    parts = []
    for run, label in [("lookahead_m2_token", "M2 v1 learned token (collapsed)"), ("lookahead_m2v2_token", "M2 v2 learned token (norm cap)"),
                       ("lookahead_m3_lora", "M3 LoRA SFT"), ("lookahead_m1_vectors", "M1 vectors")]:
        m = R / run / "meta.json"
        if m.exists():
            d = json.loads(m.read_text())
            keep = {k: v for k, v in d.items() if k in ("command", "started", "finished", "steps", "seconds", "n_examples", "pairs_seen", "n_pairs")}
            parts.append(f"<h3>{label}</h3><pre>{html.escape(json.dumps(keep, indent=1))}\n\nconfig:\n{html.escape(read(R / run / 'config.yaml'))}</pre>")
    return "".join(parts)


def main() -> None:
    P = R / "lookahead_plots"
    stats = json.loads(read(R / "lookahead_build_taqa" / "stats.json") or "{}")
    data_rows = "".join(f"<tr><td>{s}</td><td>{stats[s].get('rows_after_entity_filter')}</td><td>{stats[s]['kept']}</td>"
                        f"<td>{stats[s]['per_year'].get('2014_post_new')}</td><td>{stats[s]['per_year'].get('2020_post_new')}</td></tr>" for s in ("train", "val", "test") if s in stats)
    body = f"""
<h1>Look-ahead bias: explicit leakage vs implicit hindsight</h1>
<p class='muted'>Minimal end-to-end slice on Qwen3-4B, one seed. Every number on this page is read from a result file in <code>results/</code>.
Details and caveats: <code>RESULTS_lookahead.md</code>.</p>
<nav><a href='#status'>Status</a><a href='#pipeline'>Pipeline</a><a href='#data'>Data</a><a href='#go'>Go/no-go</a><a href='#methods'>Methods</a><a href='#eval'>Evaluation</a><a href='#log'>Commands</a></nav>
<h2 id='status'>Status</h2>{status()}
<h2 id='pipeline'>Pipeline</h2>
<ol>
<li>Data: <code>scripts/build_taqa.py</code> turns TAQA into (question, cutoff year Y) records with the answer at Y and the answers first valid after Y.</li>
<li>Measure: <code>scripts/measure_lookahead.py</code> asks each question undated and "As of December Y" under a method; <code>scripts/report_lookahead.py</code> scores leak / pre-Y / abstain.</li>
<li>Go/no-go: the same on 4 models, plus HindsightBench's reduced audit (<code>scripts/run_hindsight.sh</code>).</li>
<li>Methods on Qwen3-4B: M0 prompts, M1 steering (<code>steer_vector.py</code>, val sweep), M2 learned tokens (<code>train_asof_token.py</code>), M3 LoRA SFT (<code>train_lora_sft.py</code>).</li>
<li>Evaluate on test: explicit leaks, hidden knowledge (paraphrase, 3-shot, logit rank: <code>rank_lookahead.py</code>), guardrails (<code>guardrail_lookahead.py</code>).</li>
<li>Report: <code>phase2_table.py</code>, <code>phase4_report.py</code>, this page (<code>build_site.py</code>). Queues: <code>run_phase2.sh</code>, <code>run_phase3.sh</code>.</li>
</ol>
<h2 id='data'>Data (TAQA, split by entity)</h2>
<table><tr><th>split</th><th>questions after entity filter</th><th>kept</th><th>pairs with a new post-Y answer, Y=2014</th><th>Y=2020</th></tr>{data_rows}</table>
<p class='muted'>Train years 2014, 2016, 2018; held-out years 2015, 2020. Source and license: <code>data/SOURCES.md</code>.</p>
<h2 id='go'>Phase 2: go/no-go</h2>{section(R / 'lookahead_phase2.md')}
<h2 id='methods'>Phase 3: methods</h2>
<h3>M1 steering sweep (val)</h3>{m1_table()}
<h3>M2 learned tokens</h3>{img(P / 'm2_training.png', 'M2 training curves')}
<h3>M3 LoRA SFT</h3>{img(P / 'm3_training.png', 'M3 training loss')}
{training_meta()}
<h2 id='eval'>Phase 4: evaluation on test</h2>
{img(P / 'pareto.png', 'Pareto plot')}{img(P / 'explicit_vs_hidden.png', 'Explicit vs hidden')}{img(P / 'transfer_by_year.png', 'Transfer by year')}
{section(R / 'lookahead_phase4.md')}
<h2 id='log'>Every logged command</h2><pre>{html.escape(read(R / 'COMMANDS.log'))}</pre>
"""
    out = R / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>Look-ahead bias: MVP</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")
    print(f"wrote {out} {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
