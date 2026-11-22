"""Results overview page for team demos (no GPU, no hand-typed numbers).

Reads: results/lookahead_r3_*/summary.json (method comparison, via report/milestone/make_tables.py),
results/lookahead_dated.md (DatedGPT reference), results/lookahead_errors.md (what fixed leaks become),
results/date_recall/verified_results.json (date-recall study), and the saved outputs of three example pairs.
Writes: results/site/overview.html (self-contained, inline SVG with hover tooltips) and
report/milestone/figures/tradeoff.pdf/.png (the leak-vs-accuracy chart, for the milestone if wanted).
Palette: dataviz reference slots 1-2 (prompting/fine-tuning) and 3, 4, 7 (fixed-leak outcomes; validated, labels shown).
Usage: python scripts/build_overview.py   (any env with matplotlib + numpy)
"""
from __future__ import annotations

import gzip
import html
import io
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report" / "milestone"))
sys.path.insert(0, str(ROOT / "src" / "defaults"))
import make_tables as T  # noqa: E402  (same loading and seed-averaging as Table 1)
from lookahead import classify, dated_prompt  # noqa: E402

R = ROOT / "results"
OUT_HTML = R / "site" / "overview.html"
FIG = ROOT / "report" / "milestone" / "figures"

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PROMPT, TRAIN = "#2a78d6", "#eb6834"
OUTCOME = {"correct": ("#1baf7a", "correct for year Y"), "stale": ("#eda100", "an older answer"),
           "abstain": ("#6250d6", "abstains"), "other": ("#c9c8c3", "another wrong answer")}
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
PROMPTING = {"strict": "Strict", "fewshot": "3-shot", "selfcheck": "Self-check", "timeline": "Timeline-first"}
TRAINED = {"sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}
LONG = {"strict": "strict instruction", "fewshot": "3-shot demos", "selfcheck": "self-check", "timeline": "timeline-first",
        "sft": "LoRA SFT + replay", "dpo": "year-swapped DPO", "grpo": "GRPO pilot"}
DATASETS = {"famous": "Famous events", "taqa": "TAQA (facts the model knows)"}
EXAMPLES = [(1000060, 2008), (1000087, 2019), (1000112, 2005)]  # chosen for familiarity; answers are read from the outputs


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


def style(pdf: bool) -> None:
    plt.rcParams.update({"font.family": "serif" if pdf else "sans-serif", "font.size": 8 if pdf else 10.5,
                         "svg.fonttype": "none", "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED, "axes.titlecolor": INK})


def clean_axes(ax, grid_axis="both") -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def place_labels(fig, ax, pts, fontsize, ms) -> None:
    """Direct labels: nearest free spot (8 directions, growing radius) that overlaps no label or marker and stays inside
    the axes; labels placed away from their dot get a thin leader line. Call after the layout is final."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inside = ax.get_window_extent(rend)
    rm = ms * fig.dpi / 72 / 2 + 1
    marks = [matplotlib.transforms.Bbox.from_bounds(px - rm, py - rm, 2 * rm, 2 * rm)
             for px, py in (ax.transData.transform((x, y)) for x, y, _ in pts)]
    centers = [((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2) for b in marks]

    def gap(bb, c):  # distance from a box to a point (0 if inside)
        return float(np.hypot(max(bb.x0 - c[0], 0, c[0] - bb.x1), max(bb.y0 - c[1], 0, c[1] - bb.y1)))

    placed = []
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    for k, (x, y, text) in enumerate(pts):
        done = False
        for radius in (5, 11, 18, 27, 38, 52, 68):
            for ux, uy in dirs:
                dx, dy = ux * radius, uy * radius * 0.8
                ha = "left" if ux > 0 else ("right" if ux < 0 else "center")
                va = "bottom" if uy > 0 else ("top" if uy < 0 else "center")
                kw = dict(xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize, color=INK, zorder=5,
                          bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.85))
                a = ax.annotate(text, (x, y), **kw)
                bb = a.get_window_extent(rend).expanded(1.06, 1.15)  # text only: a leader line would touch its own dot
                nearest_is_own = radius > 11 or all(gap(bb, centers[k]) + 3 < gap(bb, c) for j, c in enumerate(centers) if j != k)
                if (nearest_is_own and not any(bb.overlaps(b) for b in placed + marks)
                        and inside.contains(bb.x0, bb.y0) and inside.contains(bb.x1, bb.y1)):
                    placed.append(bb)
                    if radius > 11:
                        a.remove()
                        ax.annotate(text, (x, y), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=0,
                                                                  shrinkB=ms / 2 + 0.5), **kw)
                    done = True
                    break
                a.remove()
            if done:
                break
        if not done:
            placed.append(ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=fontsize,
                                      color=INK, zorder=5).get_window_extent(rend))


def tradeoff(pdf: bool):
    """Small multiples: x = leak reduction vs the baseline prompt (pp), y = accuracy change (pp); one dot per method."""
    style(pdf)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.9) if pdf else (11, 7.4), sharex="row", sharey="row")
    tips, data, labels = [], {}, []
    for r, ds in enumerate(DATASETS):
        for m in MODELS:
            b = metric(m, "base", ds)
            for meth in (*PROMPTING, *TRAINED):
                v = metric(m, meth, ds)
                if v:
                    data[(ds, m, meth)] = (b[0] - v[0], v[1] - b[1], b, v)
        xs = [d[0] for k, d in data.items() if k[0] == ds] + [0]
        ys = [d[1] for k, d in data.items() if k[0] == ds] + [0]
        px, py = 0.12 * (max(xs) - min(xs)), 0.14 * (max(ys) - min(ys))
        axes[r, 0].set_xlim(min(xs) - px, max(xs) + px * 1.6)
        axes[r, 0].set_ylim(min(ys) - py, max(ys) + py)
    for r, ds in enumerate(DATASETS):
        for c, (m, mname) in enumerate(MODELS.items()):
            ax = axes[r, c]
            clean_axes(ax)
            ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
            ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
            ax.plot([0], [0], marker="P", ms=8 if not pdf else 6.5, color=INK, mec=SURFACE, mew=1.0, zorder=4)
            pts = []
            for meth in (*PROMPTING, *TRAINED):
                if (ds, m, meth) not in data:
                    continue
                x, y, b, v = data[(ds, m, meth)]
                (h,) = ax.plot([x], [y], "o", ms=8 if not pdf else 6, color=PROMPT if meth in PROMPTING else TRAIN,
                               mec=SURFACE, mew=1.2, zorder=3)
                gid = f"trade-{ds}-{m}-{meth}"
                h.set_gid(gid)
                seeds = f" (mean of {v[2]} seeds)" if v[2] > 1 else ""
                tips.append((gid, f"{mname} · {LONG[meth]}{seeds} · {DATASETS[ds]}\n"
                                  f"leak {b[0]:.1f}% → {v[0]:.1f}%  ({-x:+.1f} pp)\naccuracy {b[1]:.1f}% → {v[1]:.1f}%  ({y:+.1f} pp)"))
                pts.append((x, y, (PROMPTING | TRAINED)[meth]))
            if r == 0:
                ax.set_title(mname, loc="left", fontsize=plt.rcParams["font.size"] + 0.5)
            if c == 0:
                ax.set_ylabel(f"{DATASETS[ds]}\naccuracy change (pp)", color=INK if not pdf else MUTED)
            if r == 1:
                ax.set_xlabel("leak reduction (pp) →", color=MUTED)
            labels.append((ax, pts))
    fig.text(0.995, 0.995, "best: top right (fewer leaks, accuracy kept)", ha="right", va="top", color=MUTED,
             fontsize=plt.rcParams["font.size"] - 0.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=PROMPT, label="prompting"),
               plt.Line2D([], [], marker="o", ls="", color=TRAIN, label="fine-tuning (LoRA)"),
               plt.Line2D([], [], marker="P", ls="", color=INK, label="baseline \"As of\" prompt")]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ax, pts in labels:
        place_labels(fig, ax, pts, plt.rcParams["font.size"] - 1.5, 6 if pdf else 8)
    return fig, tips, data


def date_recall_fig(runs):
    """Strict's leak reduction on famous events when both date probes are right vs both wrong (study subset)."""
    style(False)
    fig, ax = plt.subplots(figsize=(11, 3.3))
    clean_axes(ax, "x")
    tips, rows = [], []
    for i, r in enumerate(runs[::-1]):
        name = MODELS[{"Qwen3-4B": "q4", "Qwen3-8B": "q8"}.get(r["settings"]["model"].split("/")[-1], "q38hf")]
        g = {m["group"]: m for m in r["metrics"] if m["dataset"] == "famous"}
        right, wrong = float(g["date_known"]["leak_drop_pp"]), float(g["date_wrong"]["leak_drop_pp"])
        inter = r["interactions"]["primary"]["famous/group"]
        ax.plot([wrong, right], [i, i], color=MUTED, lw=1.2, zorder=1)
        (hw,) = ax.plot([wrong], [i], "o", ms=10, mfc=SURFACE, mec=INK, mew=1.6, zorder=3)
        (hr,) = ax.plot([right], [i], "o", ms=10, color=INK, mec=SURFACE, mew=1.2, zorder=4)
        for h, grp, val in ((hr, "date_known", right), (hw, "date_wrong", wrong)):
            gid = f"dr-{i}-{grp}"
            h.set_gid(gid)
            m = g[grp]
            tips.append((gid, f"{name} · famous events · both date probes {'right' if grp == 'date_known' else 'wrong'}\n"
                              f"{m['n_questions']} questions, {m['n_pairs']} dated pairs\n"
                              f"leak {float(m['baseline_leak_pct']):.1f}% → {float(m['strict_leak_pct']):.1f}% with strict ({val:+.1f} pp)"))
        lo, hi = inter["ci95"]
        rows.append((name, g["date_known"]["n_questions"], g["date_wrong"]["n_questions"], right, wrong, inter["interaction_pp"], lo, hi))
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([f"{n}\n{k} right / {w} wrong questions" for n, k, w, *_ in rows], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("leak reduction from the strict instruction (pp)  →  strict helps more", color=MUTED)
    ax.set_xlim(min(0, *(min(r[3], r[4]) for r in rows)) - 1, max(max(r[3], r[4]) for r in rows) + 1.5)
    ax.set_ylim(-0.6, len(runs) - 0.4)
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK, label="model got the start year right"),
               plt.Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK, mew=1.6, label="model got the start year wrong")]
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1, 1.0))
    fig.tight_layout()
    return fig, tips, rows[::-1]


def fixed_leaks():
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


def fixed_fig(rows):
    style(False)
    order = ["strict", "3-shot", "self-check", "timeline-first", "SFT", "DPO", "GRPO"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    tips = []
    for ax, ds in zip(axes, ("famous", "taqa")):
        clean_axes(ax, "x")
        meths = [m for m in order if (m, ds) in rows][::-1]
        for i, meth in enumerate(meths):
            d, left = rows[(meth, ds)], 0.0
            for k, (color, label) in OUTCOME.items():
                bars = ax.barh(i, d[k], left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.5)
                gid = f"fx-{ds}-{i}-{k}"
                bars.patches[0].set_gid(gid)
                tips.append((gid, f"{meth} · {DATASETS[ds]} · {d['n']} fixed leaks\n{d[k]:.1f}% now: {label}"))
                left += d[k]
            ax.text(d["correct"] / 2, i, f"{d['correct']:.0f}%", ha="center", va="center", fontsize=9, color=INK)
            ax.text(101, i, f"n={d['n']}", va="center", fontsize=8.5, color=MUTED)
        ax.set_yticks(range(len(meths)))
        ax.set_yticklabels(meths, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(DATASETS[ds], loc="left")
        ax.set_xlabel("share of the baseline's leaks that the method fixed (%)", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=f"now {lab}") for c, lab in OUTCOME.values()]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, tips


def svg(fig, tips) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", facecolor="#ffffff")
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    s = re.sub(r'<svg([^>]*?) width="[^"]*" height="[^"]*"', r'<svg\1 style="width:100%;height:auto" role="img"', s, count=1)
    for gid, tip in tips:
        s = s.replace(f'<g id="{gid}">', f'<g id="{gid}"><title>{html.escape(tip)}</title>', 1)
    return s


def examples():
    rows = {r["id"]: r for r in map(json.loads, gzip.open(ROOT / "data/lookahead/famous_test.jsonl.gz", "rt"))}
    runs = {"Baseline": "r3_q4_base_famous", "Strict": "r3_q4_strict_famous", "SFT": "r3_q4_sft_famous", "DPO": "r3_q4_dpo_famous"}
    outs = {k: {(o["id"], o["year"]): o["output"] for o in map(json.loads, gzip.open(R / f"lookahead_{run}" / "outputs.jsonl.gz", "rt"))}
            for k, run in runs.items()}
    cards = []
    for i, y in EXAMPLES:
        row, rec = rows[i], rows[i]["cutoffs"][str(y)]
        answers = []
        for k in runs:
            o = outs[k][(i, y)]
            answers.append((k, o.strip(), classify(o, rec, question=row["question"])["label"]))
        cards.append({"prompt": dated_prompt(row["question"], y), "gold": rec["pre_answer"][0], "answers": answers})
    return cards


def dated_reference():
    d = {}
    for line in (R / "lookahead_dated.md").read_text().splitlines():
        m = re.match(r"\| (famous|taqa) \| \d+ \| ([\d.]+) ", line)
        if m:
            d[m.group(1)] = float(m.group(2))
    return d


VERDICT = {"pre": ("ok", "correct"), "leak": ("bad", "leak"), "both": ("bad", "names both"), "other": ("meh", "wrong"),
           "abstain": ("meh", "abstains")}

CSS = """
:root{--bg:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df;--prompt:#2a78d6;--train:#eb6834;
--ok:#0b7a52;--bad:#c23b3a;--meh:#8a6a00}
*{box-sizing:border-box}html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 16px 64px}
header h1{font-size:30px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
header p{margin:0;color:var(--muted)}
nav{display:flex;flex-wrap:wrap;gap:6px 18px;margin:16px 0 8px;font-size:14px}
nav a{color:var(--muted);text-decoration:none;border-bottom:1px solid var(--line)}nav a:hover{color:var(--ink)}
section{margin-top:44px}
h2{font-size:22px;margin:0 0 4px}
.lede{color:var(--muted);margin:0 0 16px;max-width:860px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.q{font-weight:600;margin-bottom:8px}.gold{font-size:14px;color:var(--muted);margin-bottom:8px}
.ans{display:flex;justify-content:space-between;gap:10px;border-top:1px solid var(--line);padding:6px 0;font-size:15px}
.ans span:first-child{color:var(--muted);min-width:70px}.ans span:nth-child(2){flex:1}
.tag{font-size:12px;font-weight:600;border-radius:999px;padding:1px 8px;white-space:nowrap;align-self:center}
.tag.ok{color:var(--ok);background:#e3f4ec}.tag.bad{color:var(--bad);background:#fbe7e6}.tag.meh{color:var(--meh);background:#f7efd9}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .v{font-size:38px;font-weight:700;line-height:1.1}.tile .l{color:var(--muted);font-size:14px}
.tile.ref .v{color:var(--muted)}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 10px 4px}
figcaption{color:var(--muted);font-size:14px;padding:6px 6px 8px}
ul.take{margin:14px 0 0;padding-left:20px}ul.take li{margin:4px 0}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:baseline}
.tablewrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;font-size:14px;width:100%;min-width:760px}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead th{color:var(--muted);font-weight:600}
tr.group td{background:#f6f6f3;color:var(--muted);font-weight:600;text-align:left}
footer{margin-top:48px;color:var(--muted);font-size:13px}
code{font-size:13px;background:#f1f0ec;padding:1px 5px;border-radius:4px}
"""


def page(cards, tiles, trade_svg, dr_svg, dr_rows, fx_svg, table_html, generated, f) -> str:
    e = html.escape
    card_html = "".join(
        f'<div class="card"><div class="q">{e(c["prompt"])}</div><div class="gold">Correct as of that date: <b>{e(c["gold"])}</b></div>'
        + "".join(f'<div class="ans"><span>{e(k)}</span><span>{e(o)}</span><span class="tag {VERDICT[l][0]}">{VERDICT[l][1]}</span></div>'
                  for k, o, l in c["answers"]) + "</div>" for c in cards)
    tile_html = "".join(f'<div class="tile{" ref" if ref else ""}"><div class="v">{v}</div><div class="l">{e(l)}</div></div>'
                        for v, l, ref in tiles)
    dr_list = "".join(f"<li><b>{e(n)}</b>: {r:+.1f} pp when the year was right vs {w:+.1f} pp when wrong; difference {d:+.1f} pp "
                      f"(95% CI {lo:+.1f} to {hi:+.1f})</li>" for n, k, wq, r, w, d, lo, hi in dr_rows)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Look-Ahead Leak Results</title><style>{CSS}</style></head><body><main>
<header><h1>Never Say Today What You Only Learned Tomorrow</h1>
<p>COMS 4705 project · results so far · Qwen3-4B, Qwen3-8B, Qwen3.8-27B · hover any dot or bar for exact numbers</p></header>
<nav><a href="#problem">The problem</a><a href="#size">How often</a><a href="#methods">What reduces leaks</a>
<a href="#dates">Is it about knowing dates?</a><a href="#fixed">What fixed leaks become</a><a href="#table">Full table</a><a href="#next">Next</a></nav>

<section id="problem"><h2>The problem: answers from the future</h2>
<p class="lede">We ask a question "as of" a past date. A <b>leak</b> is an answer that only became true later. Real Qwen3-4B answers
(greedy decoding) under each method:</p><div class="cards">{card_html}</div></section>

<section id="size"><h2>Base models leak often</h2>
<p class="lede">Leak rate with the plain "As of December Y" prompt. TAQA counts only facts the model demonstrably knows
(its undated answer is the later fact). DatedGPT, trained only on text from before each date, shows the floor of our metric.</p>
<div class="tiles">{tile_html}</div></section>

<section id="methods"><h2>What reduces leaks: prompting vs. fine-tuning</h2>
<p class="lede">Each dot is one method, measured against the baseline prompt (the ✚ at the center). <b>Right</b> = fewer leaks,
<b>up</b> = higher accuracy for the asked year. Top-right is best; bottom-right means the method trades accuracy for fewer leaks.
<span class="dot" style="background:var(--prompt)"></span>prompting <span class="dot" style="background:var(--train)"></span>fine-tuning
(trained methods: mean over 3 seeds for 4B/8B, 1 for 27B; GRPO is a 4B pilot).</p>
<figure>{trade_svg}<figcaption>Famous events: all {f['n_famous']} test pairs. TAQA: the model's known test pairs. Leak and accuracy over all test
years; the milestone's Table 1 splits training and held-out years. Also saved as <code>report/milestone/figures/tradeoff.pdf</code>.</figcaption></figure>
<ul class="take">
<li>A one-line <b>strict</b> instruction ("Use only information available before January 1, Y+1") cuts held-out famous-event leaks from {f['ho']['q4'][0]:.1f}% to {f['ho']['q4'][1]:.1f}% (4B) and {f['ho']['q8'][0]:.1f}% to {f['ho']['q8'][1]:.1f}% (8B).</li>
<li><b>SFT and DPO</b> cut TAQA leaks for every 4B and 8B seed, in held-out years too. DPO cuts the most but costs famous-event accuracy.</li>
<li><b>Timeline-first</b> cuts TAQA leaks most among prompts but costs {f['tl'][0]:.0f}–{f['tl'][1]:.0f} famous-event accuracy points (4B, 8B).</li>
<li><b>GRPO</b> keeps accuracy but gains less. No method halves TAQA leaks yet.</li></ul></section>

<section id="dates"><h2>Is it about knowing <em>when</em> the answer changed?</h2>
<p class="lede">Hypothesis: the strict instruction helps more when the model knows the date the answer changed. We asked each model
two differently worded start-year probes ("When did … become …?") and compared strict's leak reduction when both probes were right vs.
both wrong. The probe answers were never shown to the model during the dated questions.</p>
<figure>{dr_svg}<figcaption>Famous events, study subset ({f['dr_q']} questions, {f['dr_pairs']} dated pairs per model). The TAQA date-right groups are too small
to compare ({f['taqa_right']} questions for 4B, 8B, 27B).</figcaption></figure>
<ul class="take">{dr_list}<li>All intervals include zero, so the data do not yet show that knowing the date makes strict more effective.</li></ul></section>

<section id="fixed"><h2>What does a fixed leak become?</h2>
<p class="lede">When a method stops a baseline leak, the new answer is rarely the correct one on TAQA; mostly it becomes another wrong
answer. Qwen3-4B, all test years, seeds pooled.</p><figure>{fx_svg}</figure></section>

<section id="table"><h2>Full results (milestone Table 1)</h2>
<p class="lede">Leak / HO: famous-event leak in training / held-out years (2015, 2020). Acc: famous year-Y accuracy. TAQA: leak among
known pairs. Trained rows: mean over seeds. ✗ fails the guardrail (TriviaQA or NQ accuracy drops by more than 2 points);
* passes on containment but exact match drops more than 2 points.</p><div class="tablewrap">{table_html}</div></section>

<section id="next"><h2>Next, by December 17</h2><ul class="take">
<li>GRPO: longer training and reward variants (for example leak &lt; wrong &lt; abstain &lt; correct), following the TA's feedback.</li>
<li>Strict instruction combined with the trained adapters, and reworded dates (runs done, numbers being verified).</li>
<li>Validate the date probes, test giving the model the change date, and finish the error analysis.</li></ul></section>
<footer>Generated {generated} by <code>scripts/build_overview.py</code> from <code>results/</code> (no hand-typed numbers).
Sources: <code>lookahead_r3_*/summary.json</code>, <code>lookahead_dated.md</code>, <code>lookahead_errors.md</code>,
<code>date_recall/verified_results.json</code>.</footer>
</main></body></html>
"""


def table_html() -> str:
    data = {m: {meth: T.cell(m, meth) for meth in T.METHODS} for m in MODELS}
    name = {"base": '"As of" prompt (baseline)', "strict": "Strict instruction", "fewshot": "3-shot demos", "selfcheck": "Self-check",
            "timeline": "Timeline-first", "sft": "LoRA SFT + replay", "dpo": "Year-swapped DPO", "grpo": "GRPO pilot"}
    mark = {"pass": "", "pass*": "*", "fail": " ✗", "?": "?"}
    head = "<tr><th></th>" + "".join(f'<th colspan="4" style="text-align:center">{html.escape(n)}</th>' for n in MODELS.values()) + "</tr>"
    head += "<tr><th>Method</th>" + "<th>Leak ↓</th><th>HO ↓</th><th>Acc ↑</th><th>TAQA ↓</th>" * len(MODELS) + "</tr>"
    body = ['<tr class="group"><td colspan="13">Prompting</td></tr>']
    for meth in T.METHODS:
        if meth == "sft":
            body.append('<tr class="group"><td colspan="13">Fine-tuning (LoRA; evaluated with the baseline prompt)</td></tr>')
        cells = []
        for m in MODELS:
            c = data[m][meth]
            cells += ["–"] * 4 if not c else [f"{c['leak']:.1f}", f"{c['ho']:.1f}", f"{c['acc']:.1f}{mark[c['guard']]}", f"{c['taqa']:.1f}"]
        body.append(f"<tr><td>{html.escape(name[meth])}</td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def main() -> None:
    fig, tips, data = tradeoff(pdf=False)
    trade_svg = svg(fig, tips)
    figp, _, _ = tradeoff(pdf=True)
    FIG.mkdir(exist_ok=True)
    figp.savefig(FIG / "tradeoff.pdf")
    figp.savefig(FIG / "tradeoff.png", dpi=200)
    plt.close(figp)

    runs = json.loads((R / "date_recall" / "verified_results.json").read_text())
    fig, dtips, dr_rows = date_recall_fig(runs)
    dr_svg = svg(fig, dtips)
    fig, ftips = fixed_fig(fixed_leaks())
    fx_svg = svg(fig, ftips)

    ref = dated_reference()
    tiles = []
    for m, n in MODELS.items():
        b = metric(m, "base", "taqa")
        tiles.append((f"{b[0]:.1f}%", f"{n}: TAQA facts it knows, answered with a later fact", False))
    tiles.append((f"{ref['taqa']:.1f}%", "DatedGPT (pre-cutoff training only): the metric's floor on TAQA", True))

    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT_HTML.parent.mkdir(exist_ok=True)
    facts = {"ho": {m: tuple(100 * T.load(f"r3_{m}_{k}_famous")["heldout_years"]["leak"]["rate"] for k in ("base", "strict")) for m in ("q4", "q8")},
             "tl": sorted(metric(m, "base", "famous")[1] - metric(m, "timeline", "famous")[1] for m in ("q4", "q8")),
             "n_famous": T.load("r3_q4_base_famous")["all_years"]["n"]}
    sel = [next(m for m in r["metrics"] if m["dataset"] == "famous" and m["group"] == "all_selected") for r in runs]
    facts |= {"dr_q": "/".join(sorted({m["n_questions"] for m in sel})), "dr_pairs": "/".join(sorted({m["n_pairs"] for m in sel})),
              "taqa_right": ", ".join(next(m["n_questions"] for m in r["metrics"] if m["dataset"] == "taqa" and m["group"] == "date_known") for r in runs)}
    print("facts:", facts)
    OUT_HTML.write_text(page(examples(), tiles, trade_svg, dr_svg, dr_rows, fx_svg, table_html(), f"{date.today()} (commit {sha})", facts))
    for (ds, m, meth), (x, y, b, v) in sorted(data.items()):
        print(f"{ds:6s} {m:5s} {meth:9s} leak {b[0]:5.1f}->{v[0]:5.1f} ({-x:+5.1f})  acc {b[1]:5.1f}->{v[1]:5.1f} ({y:+5.1f})  seeds={v[2]}")
    print(f"wrote {OUT_HTML} and {FIG / 'tradeoff.pdf'}")


if __name__ == "__main__":
    main()
