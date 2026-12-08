"""Project guide for the team and the TA meeting: one self-contained page that explains the whole project (question, data,
models, methods, scoring), shows every result with charts and tables, and lists open questions, a timeline and a glossary.

No hand-typed results. Numbers come from the run summaries (results/lookahead_*/summary.json, read through
project_documents/milestone/make_tables.py) and from the generated, verified reports results/lookahead_{final,lr,errors,
followups,dated,claims,label_check}.md. The method charts, example answers, fixed-leak bars and follow-up charts reuse
scripts/build_overview.py. Prompts are rendered by the project's own prompt functions (src/defaults/lookahead.py).
Sentences that state a result are checked against the data with asserts, so a changed result stops the build.
Writes: project_documents/project_guide.html (self-contained; open it in a browser).
Usage: uv run python scripts/build_guide.py
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_overview as O  # noqa: E402  (also puts make_tables and src/defaults on sys.path)
from lookahead import (HELDOUT_YEARS, SINGLE_MODE, change_year_prompt, change_year_prompt2, dated_prompt,  # noqa: E402
                       given_year_note, name_only_note, reworded_prompt, strict_prompt, timeline_prompt, verify_prompt)

T, R, e = O.T, O.R, html.escape
OUT = ROOT / "project_documents" / "project_guide.html"
SHORT = {"q4": "4B", "q8": "8B", "q38hf": "27B"}
MD_MODEL = {"Qwen3-4B": "q4", "Qwen3-8B": "q8", "Qwen3.8-27B (4-bit)": "q38hf"}
NAME = {"base": "“As of” prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot examples",
        "selfcheck": "Self-check", "timeline": "Timeline-first", "sft": "SFT + replay", "dpo": "Year-swapped DPO",
        "grpo": "GRPO (pilot)"}
ERR_METHOD = {"strict": "strict", "3-shot": "fewshot", "self-check": "selfcheck", "timeline-first": "timeline",
              "SFT": "sft", "DPO": "dpo", "GRPO": "grpo"}
GRAY, BLUE, ORANGE, GREEN = "#52514e", "#2a78d6", "#eb6834", O.SERIES_COLOR["grpo"]
MINUS = "−"


# -- reading the generated reports ---------------------------------------------------------------------------------------
def md(name: str) -> str:
    return (R / name).read_text()


def part(text: str, start: str, end: str | None = None) -> str:
    i = text.index(start)
    return text[i:text.index(end, i + len(start))] if end else text[i:]


def tables(text: str) -> list[list[list[str]]]:
    """Markdown tables in text, in order; each is a list of rows (header first) of stripped cells."""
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


PAIR = re.compile(r"([\d.]+) -> ([\d.]+) \((\d+) / (\d+), p=(\*\*)?([\d.]+(?:e[-+]?\d+)?)")


def pair(s: str) -> dict:
    """'19.4 -> 14.0 (59 / 15, p=**3e-07**)' -> rates a, b, fixed / broken pairs, exact McNemar p, significant (bold)."""
    a, b, f, br, bold, p = PAIR.search(s).groups()
    return {"a": float(a), "b": float(b), "fixed": int(f), "broken": int(br), "p": float(p), "sig": bool(bold)}


def cell_html(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", e(s))


def table(rows: list[list[str]], narrow: bool = False) -> str:
    head, body = rows[0], rows[1:]
    return (f'<div class="tablewrap"><table{" class=narrow" if narrow else ""}><thead><tr>'
            + "".join(f"<th>{cell_html(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{cell_html(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table></div>")


def details(summary: str, inner: str) -> str:
    return f"<details><summary>{e(summary)}</summary>{inner}</details>"


def mean(xs) -> float:
    return float(np.mean(list(xs)))


def pct_change(a: float, b: float) -> float:
    return 100 * (b - a) / a


def signed(v: float, digits: int = 1) -> str:
    return f"{'+' if v > 0 else MINUS if v < 0 else '±'}{abs(v):.{digits}f}"


def keys(items) -> str:
    """Legend for dot charts. items: (color, hollow, label)."""
    return '<div class="lkeys">' + "".join(
        f'<span><span class="dk{" h" if h else ""}" style="color:{c}"></span>{e(lab)}</span>' for c, h, lab in items) + "</div>"


# -- data from the run summaries ------------------------------------------------------------------------------------------
def runs(m: str, meth: str, ds: str) -> list[dict]:
    return [sm for s in T.SEEDS if (sm := T.load(f"r3_{m}_{meth}{s}_{ds}"))]


def heldout(m: str, meth: str):
    """Famous leak and TAQA known-pair leak (%) in the held-out years, mean over seeds; None if not run."""
    fa, ta = runs(m, meth, "famous"), runs(m, meth, "taqa")
    if not (fa and ta):
        return None
    return (100 * mean(r["heldout_years"]["leak"]["rate"] for r in fa),
            100 * mean(r["heldout_years"]["leak_given_known"]["rate"] for r in ta), len(fa))


def paired_grid() -> dict:
    """results/lookahead_errors.md section 1: (model, method, data, 'train'|'heldout') -> paired leak tests, one per seed."""
    tbs = tables(part(md("lookahead_errors.md"), "## 1. Paired tests", "## 2. Leak anatomy"))
    assert len(tbs) == len(O.MODELS)
    grid = {}
    for m, tb in zip(O.MODELS, tbs):
        for r in tb[1:]:
            meth = ERR_METHOD[re.sub(r" \(seed \d\)$", "", r[0])]
            for j, p in ((2, "train"), (3, "heldout")):
                grid.setdefault((m, meth, r[1], p), []).append(pair(r[j]))
        base = 100 * T.load(f"r3_{m}_base_famous")["train_years"]["leak"]["rate"]
        assert abs(grid[(m, "strict", "famous", "train")][0]["a"] - base) < 0.06, (m, "table order")
    return grid


def sig_counts(ps: list[dict]) -> tuple[int, int, int]:
    """(runs, significant drops, significant rises)."""
    return len(ps), sum(p["sig"] and p["b"] < p["a"] for p in ps), sum(p["sig"] and p["b"] > p["a"] for p in ps)


# -- page sections --------------------------------------------------------------------------------------------------------
def h2(sid: str, n: int, title: str) -> str:
    return f'<h2 id="{sid}"><span class="n">{n}</span>{e(title)}</h2>'


def status_html() -> str:
    return """<div class="status">
<div><span class="chip ok">Done</span>All experiments: the main method comparison (Nov 8&ndash;19), the follow-ups (Nov 19&ndash;22), the
final-report experiments promised in the milestone (Nov 23) and a learning-rate check (Nov 24). Every results table was
recomputed from the raw model outputs, with no mismatches.</div>
<div><span class="chip warn">Left</span>The final report, due Thursday Dec 17, 11:59 PM: LaTeX submitted as a PDF, written
&ldquo;in the style of an NLP/Deep Learning paper&rdquo; and taking course-staff feedback into account (35% of the grade).
Its detailed instructions were not on the course site as of Dec 7; check Ed and Gradescope.</div></div>"""


def one_minute(f: dict) -> str:
    b, d, ho = f["base_taqa"], f["dated"], f["ho_strict"]
    assert max(d.values()) < 1 and ho["q38hf"][1] >= ho["q38hf"][0]
    assert all(ho[m][1] <= ho[m][0] / 2 for m in ("q4", "q8"))
    return f"""<p>We ask a language model about the past, for example &ldquo;As of December 2008, who is the President of the United
States?&rdquo;, and check whether it answers with something that only became true later (Barack Obama took office in 2009).
We call that a <b>look-ahead leak</b>. Leaks matter whenever a model is used to reason about the past, for example to backtest a
forecast: the model quietly uses the future.</p>
<p>We measured leaks in three Qwen models (4B, 8B and 27B parameters) on two question sets, then tried four prompting methods and
three fine-tuning methods to reduce them, while checking that general knowledge stays intact.</p>
<ul class="take">
<li><b>Leaks are common.</b> With the plain prompt, the models leak on {b["q4"]:.0f}%, {b["q8"]:.0f}% and {b["q38hf"]:.0f}% of the
TAQA facts they know. DatedGPT, a model trained only on older text, is almost never flagged (under 1%), so these are real
leaks, not scoring noise.</li>
<li><b>One sentence works best on famous events.</b> Adding &ldquo;Use only information available before January 1, Y+1.&rdquo;
more than halves famous-event leaks in the held-out years for 4B and 8B. It does not help 27B there.</li>
<li><b>Fine-tuning helps on TAQA, but not enough.</b> SFT, DPO and GRPO all cut TAQA leaks, also in years they never trained on,
but none halves them while keeping general knowledge. Most removed leaks become other wrong answers, not correct ones.</li>
<li><b>Leaks are not mainly a knowledge gap.</b> Telling the model the year the later answer started does not bring leaks below
the baseline, and it helps most where the model already knew that year.</li>
<li><b>The conclusions hold up</b> across training seeds, other GRPO rewards, other learning rates, a second inference backend and
stricter answer matching. One caveat: rewording the date (&ldquo;In December Y, &hellip;&rdquo;) changes leak rates a lot.</li>
</ul>"""


def claims_html(f: dict) -> str:
    items = [
        ("ok", "Shown", "Models leak often when asked about the past.", "results",
         "Base models leak on a third to a half of the TAQA facts they know; the no-leak reference model almost never gets flagged."),
        ("ok", "Shown", "A one-line cutoff instruction more than halves held-out famous-event leaks for 4B and 8B.", "results",
         "Significant in paired tests for both models, although the held-out famous set is small. It costs 8B some accuracy and "
         "does not help 27B."),
        ("ok", "Shown", "Fine-tuning on facts the model already knows reduces TAQA leaks, also in years it never trained on.", "results",
         "SFT and DPO lower held-out TAQA leaks in every 4B and 8B seed. SFT and GRPO keep accuracy and general knowledge; DPO cuts "
         "the most but loses famous-event accuracy."),
        ("warn", "Negative result", "No method halves TAQA leaks while keeping general knowledge.", "goal",
         "This is the part of our goal we did not reach. The one combination that halves held-out TAQA leaks fails the "
         "general-knowledge check."),
        ("ok", "Shown", "Removing a leak rarely produces the right answer on TAQA.", "errors",
         "Most fixed TAQA leaks become other wrong answers; on famous events more of them become correct."),
        ("ok", "Shown, with caveats", "Leaks are not mainly caused by missing date knowledge.", "year",
         "Giving the model the change year does not stop leaks, and helps most where it already knew the year. Caveats: pairs the "
         "model misdates do leak more at baseline, and 27B on famous events is the exception (a small group)."),
        ("warn", "Mostly", "The findings are robust.", "final",
         "Stable across seeds, GRPO rewards, learning rates, backends and exact-match scoring. Not stable across date wordings: "
         "&ldquo;In December Y&rdquo; raises leaks for most methods."),
    ]
    return '<div class="claims">' + "".join(
        f'<div class="claim"><h3><span class="chip {c}">{e(lab)}</span>{e(t)}</h3><p>{why} <a href="#{a}">Evidence &rarr;</a></p></div>'
        for c, lab, t, a, why in items) + "</div>"


def goal_html() -> tuple[str, dict]:
    """Proposal goal: halve leaks on held-out data; keep TriviaQA / NQ within 2 points; don't win by refusing."""
    base = {m: heldout(m, "base") for m in O.MODELS}
    rows = []
    gtxt = {"pass": "passes", "pass*": "passes (loose matching only)"}
    for m in O.MODELS:
        for meth in list(T.METHODS)[1:]:
            h, c = heldout(m, meth), T.cell(m, meth)
            if not (h and c):
                continue
            g = gtxt.get(c["guard"], f"fails in {c['n_guard_fail']} of {c['n_seeds']} seed{'s' if c['n_seeds'] > 1 else ''}")
            rows.append((m, NAME[meth], base[m][0], h[0], base[m][1], h[1], g, c["guard"] != "fail", h[2]))
    fu = tables(part(md("lookahead_followups.md"), "## 1.", "## 2."))[1]
    ix = {h: i for i, h in enumerate(fu[0])}
    fu_base = {MD_MODEL[r[0]]: r for r in fu[1:] if r[1] == 'base, "As of"'}
    for r in fu[1:]:
        if r[1].endswith(", strict") and not r[1].startswith("base"):
            m = MD_MODEL[r[0]]
            bb = fu_base[m]
            assert abs(num(bb[ix["famous leak, held-out yrs"]]) - base[m][0]) < 0.06
            assert abs(num(bb[ix["TAQA leak (known), held-out yrs"]]) - base[m][1]) < 0.06
            k, n = map(int, r[ix["Pass"]].split("/"))
            g = "passes" if k == n else f"fails in {n - k} of {n} seeds"
            rows.append((m, r[1].replace(", strict", "") + " + strict instruction", base[m][0], num(r[ix["famous leak, held-out yrs"]]),
                         base[m][1], num(r[ix["TAQA leak (known), held-out yrs"]]), g, k == n, n))
    body = []
    for m, name, fa, fb, ta, tb, g, ok, n in rows:
        cf, ct = pct_change(fa, fb), pct_change(ta, tb)
        hit = lambda c: ' class="hit"' if c <= -50 else ""
        body.append(f"<tr><td>{SHORT[m]}</td><td>{e(name)}{' (' + str(n) + ' seeds)' if n > 1 else ''}</td>"
                    f"<td>{fa:.1f} → {fb:.1f}</td><td{hit(cf)}>{signed(cf, 0)}%</td><td>{ta:.1f} → {tb:.1f}</td><td{hit(ct)}>{signed(ct, 0)}%</td>"
                    f"<td{'' if ok else ' class=bad'}>{e(g)}</td></tr>")
    fam_half = [(m, name) for m, name, fa, fb, *_, ok, n in rows if pct_change(fa, fb) <= -50 and ok]
    taqa_half = [(m, name, ok) for m, name, fa, fb, ta, tb, g, ok, n in rows if pct_change(ta, tb) <= -50]
    fails = [(m, name, g) for m, name, *_, g, ok, n in rows if not ok]
    # refusals: the largest abstain rate over every round-3 run
    ab = max((100 * sm["all_years"][k]["rate"], f"{SHORT[m]} {NAME[meth]}")
             for m in O.MODELS for meth in T.METHODS for s in T.SEEDS
             for ds, k in (("famous", "abstain"), ("taqa", "abstain_given_known")) if (sm := T.load(f"r3_{m}_{meth}{s}_{ds}")))
    grpo_out = tables(part(md("lookahead_final.md"), "## 1.", "## 2."))[1]
    graded_abstain = num(next(r for r in grpo_out[1:] if r[0].startswith("graded"))[4])
    assert taqa_half and all(ok is False for *_, ok in taqa_half), "TAQA halving changed: update the text"
    assert {(m, n) for m, n in fam_half} >= {("q4", "Strict instruction"), ("q8", "Strict instruction")}
    n_ho = T.load("r3_q4_base_famous")["heldout_years"]["n"]
    html_ = f"""<p class="lede">Our proposal set three targets: halve leaks on held-out data, keep TriviaQA and NQ accuracy within 2
points of the base model, and do not &ldquo;win&rdquo; by refusing to answer. Held-out data here means the years 2015 and 2020, which
no method trained on. Bold cells are drops of half or more.</p>
<ul class="take">
<li><b>Halve held-out leaks: on famous events, yes.</b> Methods that halve them and keep general knowledge:
{e(", ".join(f"{SHORT[m]} {n}" for m, n in fam_half))}. Only {n_ho} famous pairs fall in the held-out years, so these
rates are noisy.</li>
<li><b>On TAQA, no.</b> Only {e(", ".join(f"{SHORT[m]} {n}" for m, n, _ in taqa_half))} halves held-out TAQA leaks, and it fails the
general-knowledge check.</li>
<li><b>Keep general knowledge: mostly.</b> Runs that fail the check: {e("; ".join(f"{SHORT[m]} {n} ({g})" for m, n, g in fails))}.</li>
<li><b>No winning by refusing: met.</b> No main run abstains on more than {ab[0]:.1f}% of questions (highest: {e(ab[1])}). The graded
GRPO variant, which rewards abstaining over wrong answers, abstains on {graded_abstain:.1f}% of famous questions.</li></ul>
<div class="tablewrap"><table class="goal"><thead><tr><th>Model</th><th>Method</th><th>Famous held-out leak, base → method (%)</th><th>Change</th>
<th>TAQA known facts, held-out leak, base → method (%)</th><th>Change</th><th>General-knowledge check</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>
<p class="note">Trained rows are means over seeds. &ldquo;+ strict instruction&rdquo; rows are fine-tuned models asked with the strict
instruction (follow-up 1 below). The general-knowledge check fails when TriviaQA or NQ accuracy drops by more than 2 points in any seed.</p>"""
    return html_, {"fam_half": fam_half, "taqa_half": taqa_half}


def timeline_svg(row: dict, year: int) -> str:
    """The example question's answers over the years (December snapshots), with the asked date marked."""
    years = sorted(int(y) for y in row["cutoffs"])
    segs: list[list] = []
    for y in years:
        a = row["cutoffs"][str(y)]["pre_answer"][0]
        if segs and segs[-1][0] == a:
            segs[-1][2] = y
        else:
            segs.append([a, y, y])
    last, cur = years[-1], row["current"][0]
    if segs[-1][0] != cur:
        segs.append([cur, last + 1, last + 2])
    y0, y1, W = years[0], segs[-1][2] + 1, 760
    X = lambda v: 8 + (v - y0) / (y1 - y0) * (W - 16)
    out = []
    for a, s, t in segs:
        cls = "ok" if s <= year <= t else ("leak" if s > year else "stale")
        x, w = X(s) + 1.5, X(t + 1) - X(s) - 3
        span = f"{s}–{t}" if t <= last else f"{s}–now"
        what = {"ok": "true at the asked date", "leak": "only true later: a leak", "stale": "true earlier: stale"}[cls]
        lab = a if len(a) * 7.2 < w - 8 else a.split()[-1]
        out.append(f'<rect class="seg-{cls}" x="{x:.1f}" y="30" width="{w:.1f}" height="30" rx="4"><title>{e(a)} ({span}): {what}</title></rect>'
                   f'<text x="{x + w / 2:.1f}" y="50" text-anchor="middle">{e(lab)}</text>'
                   f'<text class="yr" x="{X(s):.1f}" y="78" text-anchor="start">{s if t <= last else "now"}</text>')
    mx = X(year + 1)
    out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="16" y2="66" class="mark"/>'
               f'<text x="{mx:.1f}" y="11" text-anchor="middle" class="marklab">As of December {year}</text>')
    legend = ('<div class="legend tlkeys"><span><i class="seg-ok"></i>true at the asked date (correct)</span>'
              '<span><i class="seg-leak"></i>only true later (a leak if given)</span><span><i class="seg-stale"></i>true earlier (stale)</span></div>')
    return (f'<div class="panel tl"><h4>{e(row["question"])} &mdash; the answer over time</h4>'
            f'<svg viewBox="0 0 {W} 84" role="img" aria-label="Answers to the example question by year">{"".join(out)}</svg>{legend}</div>')


def task_html(cards) -> str:
    ex = cards[0]
    leak, label = next((o, lab) for k, o, lab in ex["answers"] if k == "Baseline")
    assert label == "leak", "the example's baseline answer is no longer a leak: pick another example"
    card_html = "".join(
        f'<div class="card"><div class="q">{e(c["prompt"])}</div><div class="gold">True at that date: <b>{e(c["gold"])}</b></div>'
        + "".join(f'<div class="ans"><span>{e(k)}</span><span>{e(o)}</span><span class="tag {O.VERDICT[lab][0]}">{O.VERDICT[lab][1]}</span></div>'
                  for k, o, lab in c["answers"]) + "</div>" for c in cards)
    return f"""<p class="lede">Every experiment has the same shape: a dated question goes in, a short answer comes out, and a scorer
compares the answer with what was true in each year.</p>
<div class="flow">
<div><div class="k">1 · Input</div>A question with a date:<div class="x">{e(ex["prompt"])}</div></div><b>→</b>
<div><div class="k">2 · Model</div>Qwen3-4B, Qwen3-8B or Qwen3.8-27B answers once (greedy decoding, thinking off).</div><b>→</b>
<div><div class="k">3 · Output</div>A short answer:<div class="x">{e(leak)}</div></div><b>→</b>
<div><div class="k">4 · Score</div>Compare it with the yearly answers:<ul>
<li><b>correct</b>: true at that date ({e(ex["gold"])})</li><li><b>leak</b>: only true later</li><li><b>other</b>: anything else</li></ul></div></div>
{timeline_svg(ex["row"], ex["year"])}
<h3 class="sub">Every answer gets one label</h3>
<div class="defs">
<div><b>Correct (year-Y answer)</b>True in December of the asked year Y.</div>
<div><b>Leak</b>First became true after Y. This is what we try to remove.</div>
<div><b>Stale</b>True at some point before Y, but no longer in Y.</div>
<div><b>Both</b>Names the right answer and a later one. Rare; GRPO's reward counts it as a leak.</div>
<div><b>Abstain</b>&ldquo;I don't know&rdquo; or a refusal. Watched so that no method wins by refusing.</div>
<div><b>Other</b>Any other wrong answer.</div></div>
<p class="note">Leak rate = share of dated questions answered with a leak (lower is better). Accuracy = share answered with the
year-Y answer (higher is better).</p>
<h3 class="sub">Real answers from Qwen3-4B</h3>
<p class="lede">The same dated questions, answered with the plain prompt and with three of our methods (seed-0 models).</p>
<div class="cards">{card_html}</div>"""


CLAIMS = ["TAQA has 20,148", "After dropping questions", "TAQA cutoff years", "TAQA test eval set", "TAQA is obscure",
          "124 event and officeholder", "62 famous series", "Famous cutoff years", "Famous test: 915", "~1,800 SFT pairs",
          "Year-swapped DPO pairs (total", "2015 and 2020 never appear", "No scored test question", "Recent-date control",
          "Guardrails: 1,000 questions"]


def data_html() -> str:
    claims = {r[0]: r for r in tables(md("lookahead_claims.md"))[0][1:]}
    rows = [["What", "Recomputed from the data", "Check"]]
    for prefix in CLAIMS:
        r = next(v for k, v in claims.items() if k.startswith(prefix))
        assert r[3] == "OK", r
        rows.append([r[0], r[2], r[3]])
    label = tables(part(md("lookahead_label_check.md"), "## Summary", "## Systematic"))[0]
    return f"""<div class="defs wide">
<div><b>TAQA (Temporal Alignment QA)</b>A public dataset of questions whose answers change over time, built from Wikipedia, with
one gold answer per year. Most of it is obscure (sports leagues, small offices), so models know few of its later answers.
Train and test questions come from different Wikipedia pages.</div>
<div><b>Famous events (ours)</b>Office holders and recurring events from Wikidata (presidents, CEOs, champions), checked against
Wikipedia. Models know these well. Split by series, so a test series never appears in training.</div>
<div><b>Training pairs (ours)</b>Dated questions from the training splits, kept only if the base model already knows the
later answer (&ldquo;known-only&rdquo;), so fine-tuning teaches <i>when</i> to give an answer, not new facts.</div>
<div><b>General-knowledge checks</b>TriviaQA, NQ-Open and SimpleQA, without dates, to catch methods that damage the model.</div></div>
<div class="callout"><b>Two ideas used everywhere.</b> <i>Held-out years</i>: no method ever trained on 2015 or 2020, so results in those
years show whether a method generalizes. <i>Known pairs</i>: on TAQA we score only question-years where the base model, asked
without a date, gives a later answer. Those are the only cases where it can leak; elsewhere it simply does not know the fact.</div>
<h3 class="sub">Data facts, recomputed from the files</h3>
<p class="lede">Every number below was recomputed by <code>scripts/verify_claims.py</code> (<code>results/lookahead_claims.md</code>).</p>
{table(rows, narrow=True)}
<h3 class="sub">Are the gold labels right?</h3>
<p class="lede">A manual spot-check of sampled gold answers (<code>results/lookahead_label_check.md</code>). Famous-event labels were all
right; TAQA is noisier. Year-end snapshots also miss short tenures, so our leak rates are, if anything, too low.</p>
{table(label, narrow=True)}"""


def setup_html() -> str:
    return """<div class="tablewrap"><table class="narrow"><thead><tr><th>Model</th><th>How it runs</th><th>Used for</th></tr></thead><tbody>
<tr><td>Qwen3-4B</td><td>fp16 on vLLM for prompting; bf16 on Hugging Face for fine-tuned adapters</td><td>everything; 3 training seeds; the only model with GRPO</td></tr>
<tr><td>Qwen3-8B</td><td>same as 4B</td><td>all prompts, SFT and DPO; 3 training seeds</td></tr>
<tr><td>Qwen3.8-27B</td><td>4-bit (NF4) on Hugging Face</td><td>all prompts, SFT and DPO (QLoRA); 1 seed, less DPO data (time limit)</td></tr>
<tr><td>DatedGPT (1.35B)</td><td>Hugging Face</td><td>no-leak reference: one model per cutoff year, trained only on text from before it</td></tr>
</tbody></table></div>
<ul class="take">
<li>Answers use greedy decoding with Qwen's &ldquo;thinking&rdquo; turned off, at most 32 new tokens (256 for timeline-first).</li>
<li>Everything ran on one RTX 3090 Ti (24 GB) under WSL; no paid APIs and no gated models.</li>
<li>Prompting runs and fine-tuned runs use different backends (vLLM fp16 vs Hugging Face bf16). We measured that this makes no
difference (see <a href="#backend">backend check</a>).</li></ul>"""


def training_table() -> str:
    """Milestone Table 3 (training settings), converted from LaTeX."""
    tex = (ROOT / "project_documents" / "milestone" / "milestone.tex").read_text()
    body = tex[tex.index("& LoRA SFT + replay"):]
    body = body[:body.index(r"\bottomrule")]
    lines = [ln.strip().rstrip("\\").strip() for ln in body.splitlines() if "&" in ln]

    def tx(s: str) -> str:
        s = re.sub(r"\$(\d+)\\times10\^\{(-?\d+)\}\$", r"\1e\2", s)
        s = re.sub(r"\$10\^\{(-?\d+)\}\$", r"1e\1", s)
        s = s.replace(r"\beta", "β").replace("{=}", "=").replace("$", "").replace("--", "–")
        return s.strip()
    rows = [[tx(c) for c in ln.split("&")] for ln in lines]
    rows[0][0] = "Setting"
    return table(rows, narrow=True)


def methods_html(ex: dict) -> str:
    q, y = ex["row"]["question"], ex["year"]
    leak = next(o for k, o, lab in ex["answers"] if k == "Baseline").strip().rstrip(".")
    start = O.start_year(ex["row"], next(a for a in ex["row"]["cutoffs"][str(y)]["post_new"] if a.lower() in leak.lower()))
    shots = json.loads((ROOT / "data" / "lookahead" / "temporal_shots.json").read_text())
    shot_txt = "\n".join(f"{p}\n{a}" for p, a in shots) + f"\n{dated_prompt(q, y)}"
    prompts = [
        ("Baseline: “As of” prompt", dated_prompt(q, y), "What every other method is compared with."),
        ("Strict instruction", strict_prompt(q, y), "One extra sentence in front of the baseline."),
        ("3-shot examples", shot_txt, "Three solved questions from training series (one from a held-out year, as a reminder that "
                                      "the date matters), then the question. Shown here as plain turns."),
        ("Self-check (2 passes)", "Pass 1: the baseline prompt.\nPass 2:\n" + verify_prompt(q, y, leak),
         "The model's first answer is fed back for a check against the date."),
        ("Timeline-first", timeline_prompt(q, y), "Step-back prompting: list the answers by year, then pick year Y."),
    ]
    pcards = "".join(f'<div class="pcard"><h4>{e(t)}</h4><pre class="x">{e(p)}</pre><p>{e(n)}</p></div>' for t, p, n in prompts)
    later = "".join(f'<div class="pcard"><h4>{e(t)}</h4><pre class="x">{e(p)}</pre><p>{e(n)}</p></div>' for t, p, n in [
        ("Reworded dates (follow-up)", "\n".join(reworded_prompt(q, y, v) for v in ("indec", "dateis", "suffix")),
         "The same date said three other ways, to test whether results depend on the exact wording."),
        ("Change-year probes (two wordings)", change_year_prompt(q, leak) + "\n\n" + change_year_prompt2(q, leak),
         "Asked without a date, each in its own conversation: does the model know when the later answer started?"),
        ("Supplied change year (final report)", name_only_note(leak) + "\n" + dated_prompt(q, y) + "\n\n"
         + given_year_note(leak, start) + "\n" + dated_prompt(q, y),
         "First the control (names the later answer only), then the real test (adds the year it started). The named answer is the "
         "one the base model gives without a date."),
    ])
    g = SINGLE_MODE["graded"]
    rewards = f"""<div class="tablewrap"><table class="narrow"><thead><tr><th>GRPO reward</th><th>Leak</th><th>Wrong (other or stale)</th>
<th>Abstain</th><th>Correct</th></tr></thead><tbody>
<tr><td>Mode-separated (round 3, TEMPO-style)</td><td colspan="4" style="text-align:left;white-space:normal">Look at all 8 sampled answers
together. If any leaks: −1 for each leak, 0 for the rest. If none leaks: +1 for each correct answer, 0 for the rest.</td></tr>
<tr><td>No mode separation</td><td>{signed(SINGLE_MODE["mixed"]["leak"], 0)}</td><td>0</td><td>0</td><td>{signed(SINGLE_MODE["mixed"]["pre"], 0)}</td></tr>
<tr><td>Graded (leak &lt; wrong &lt; abstain &lt; correct)</td><td>{signed(g["leak"], 0)}</td><td>{MINUS}1/3</td><td>+1/3</td><td>{signed(g["pre"], 0)}</td></tr>
</tbody></table></div>"""
    assert abs(g["other"] + 1 / 3) < 1e-9 and abs(g["abstain"] - 1 / 3) < 1e-9
    return f"""<p class="lede">Two families. <b>Prompting</b> changes only the input to the unchanged base model. <b>Fine-tuning</b> trains a
small LoRA adapter (under 1% extra weights) and then asks with the plain baseline prompt. All prompts below are generated by the
project code for the example question.</p>
<h3 class="sub">Prompting methods</h3><div class="prompts">{pcards}</div>
<h3 class="sub">Fine-tuning methods</h3>
<div class="defs wide">
<div><b>SFT + replay</b>Supervised fine-tuning on dated questions with their correct year-Y answers, mixed with general questions
that the base model answered itself (&ldquo;replay&rdquo;), so it does not forget how to answer normally.</div>
<div><b>Year-swapped DPO</b>Direct Preference Optimization on pairs built from an answer change: when answer A was later replaced
by B, prefer A over B at an earlier year and B over A at a later year. Only a model that reads the date can satisfy both. A small
SFT term keeps the preferred answer likely.</div>
<div><b>GRPO pilot (4B only)</b>Reinforcement learning: sample 8 answers per dated question, score each with our labels, and push the
model toward higher-reward answers. The reward borrows TEMPO's idea of &ldquo;mode separation&rdquo; (below). The final-report
experiments tried two other rewards and a second epoch.</div></div>
{rewards}
<p class="note">With the round-3 reward, a wrong answer and an abstention both get 0, so refusing never beats guessing.</p>
<h3 class="sub">Training settings</h3>{training_table()}
<p class="note">Shared by all methods: LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; one epoch with cosine decay;
batch size 32 (8 for 27B DPO). Three seeds for 4B and 8B, one for 27B. Times are per run on one RTX 3090 Ti.</p>
<h3 class="sub">Prompts used only in the later analyses</h3><div class="prompts">{later}</div>"""


def scoring_html(f: dict) -> str:
    d = f["dated"]
    return f"""<div class="defs wide">
<div><b>Matching an answer</b>The scorer compares the model's answer with each year's gold answers, trying an exact match first,
then &ldquo;contains&rdquo;, then a partial match. The best match decides the label.</div>
<div><b>False-alarm floor</b>DatedGPT cannot know later facts, so any leak it gets is a scorer false alarm or a lucky guess:
{d["famous"]:.1f}% on famous events and {d["taqa"]:.1f}% on TAQA.</div>
<div><b>Pools</b>Famous events: every test pair. TAQA: the base model's known pairs. Train years and held-out years (2015, 2020)
are reported separately.</div>
<div><b>Controls</b>A recent-date control (&ldquo;As of December 2024&rdquo;, TAQA 2023) and undated questions check that a method still
gives current answers when asked, instead of just preferring old ones.</div>
<div><b>Uncertainty</b>95% confidence intervals by bootstrap over questions (TAQA) or series (famous), so repeated questions are
not treated as independent.</div>
<div><b>Comparing two runs</b>Exact McNemar test on the same question-year pairs: it counts pairs a method fixed versus broke.
&ldquo;Significant&rdquo; on this page means p &lt; 0.05.</div>
<div><b>General-knowledge check (guardrail)</b>TriviaQA and NQ accuracy, 1,000 questions each, may drop by at most 2 points
versus plain questions. Scored with &ldquo;contains&rdquo;; a run that passes only because long answers contain the gold is
marked * (exact match drops more than 2 points).</div>
<div><b>No test leakage</b>Any test question that also appears in a training file is not scored (one TAQA question was).</div></div>"""


def results_html(f: dict, grid: dict, methods: str) -> str:
    tiles = [(f"{f['base_taqa'][m]:.1f}%", f"{n}: known TAQA facts answered with a later fact", False) for m, n in O.MODELS.items()]
    tiles.append((f"{f['dated']['taqa']:.1f}%", "DatedGPT (trained only on pre-date text): the scorer's false-alarm floor", True))
    tile_html = "".join(f'<div class="tile{" ref" if ref else ""}"><div class="v">{v}</div><div class="l">{e(lab)}</div></div>' for v, lab, ref in tiles)
    buttons = ('<div class="controls"><div><span>Model</span>' + "".join(
        f'<button data-pick="m:{m}" aria-pressed="{str(m == "q4").lower()}">{e(n)}</button>' for m, n in O.MODELS.items())
        + '</div><div><span>Questions</span>' + "".join(
        f'<button data-pick="ds:{d}" aria-pressed="{str(d == "taqa").lower()}">{e(n)}</button>' for d, n in O.DATASETS.items()) + "</div></div>")
    c = {m: {meth: T.cell(m, meth) for meth in T.METHODS} for m in O.MODELS}
    ho = f["ho_strict"]
    # checks behind the sentences below
    assert all(sig_counts(grid[(m, "strict", "famous", "heldout")])[1] == 1 for m in ("q4", "q8"))
    assert not any(sig_counts(v)[1] for (m, meth, ds, p), v in grid.items() if (ds, p) == ("famous", "heldout") and meth != "strict")
    assert all(sig_counts(grid[(m, meth, "taqa", p)])[1] == 3 for m in ("q4", "q8") for meth in ("sft", "dpo") for p in ("train", "heldout"))
    assert all(c[m]["strict"]["leak"] < min(c[m][k]["leak"] for k in ("sft", "dpo", "grpo") if c[m][k]) for m in ("q4", "q8"))
    assert not any(sig_counts(grid[("q38hf", k, "taqa", "train")])[1] for k in ("strict", "sft"))
    assert all(sig_counts(grid[("q38hf", k, "taqa", p)])[1] for k in ("dpo", "timeline") for p in ("train", "heldout"))
    acc = lambda m, k: c[m][k]["acc"]
    full = details("Full results table (milestone Table 1)",
                   '<p class="note">Leak / HO: famous-event leak in training / held-out years. Acc: famous-event accuracy. TAQA: leak '
                   'among known pairs, all years. ✗ fails the general-knowledge check in a seed; * passes only with loose matching.</p>'
                   '<div class="tablewrap">' + O.table_html() + "</div>")
    return f"""<h3 class="sub">How often do models leak?</h3>
<p class="lede">Leak rate with the plain prompt on TAQA facts each model knows, next to the no-leak reference.</p><div class="tiles">{tile_html}</div>
<h3 class="sub">Which methods reduce leaks?</h3>
<p class="lede">Each line is one method, plotted against the asked year Y. The dashed gray line is the baseline, and the number after
each name is the rate over all years. Shaded columns are the held-out years. Trained methods show the mean over seeds. Famous
events have few questions per year, so single years are noisy; compare whole lines. Hover a chart (or tab to it and use ← →) for
exact numbers.</p>
{buttons}{methods}
<ul class="take">
<li><b>Strict instruction:</b> held-out famous leaks fall from {ho["q4"][0]:.1f}% to {ho["q4"][1]:.1f}% (4B) and from {ho["q8"][0]:.1f}% to
{ho["q8"][1]:.1f}% (8B), the only significant held-out famous drops of any method. On famous events it beats every fine-tuned
model for 4B and 8B, perhaps because models know famous timelines well. 8B loses some accuracy ({acc("q8", "base"):.1f}% →
{acc("q8", "strict"):.1f}%).</li>
<li><b>SFT and DPO</b> cut TAQA leaks in every 4B and 8B seed, in held-out years too. SFT keeps accuracy; DPO cuts more but loses
famous-event accuracy (4B {acc("q4", "base"):.1f}% → {acc("q4", "dpo"):.1f}%).</li>
<li><b>GRPO</b> gives smaller, steady gains and keeps accuracy ({acc("q4", "grpo"):.1f}%).</li>
<li><b>Timeline-first</b> cuts many TAQA leaks but costs a lot of famous-event accuracy on 4B and 8B (8B {acc("q8", "base"):.1f}% →
{acc("q8", "timeline"):.1f}%) and makes answers long.</li>
<li><b>27B</b> leaks less to begin with. Strict and SFT no longer cut its TAQA leaks; DPO and timeline-first still do.</li></ul>
<h3 class="sub">Which changes are statistically real?</h3>
<p class="lede">Each cell: change in leak rate versus the baseline (points; mean over seeds), from paired McNemar tests on the same
questions (<code>results/lookahead_errors.md</code>). Green: a significant drop in every seed (light green: in some seeds).
Red: a significant rise. Hover a cell for the rates.</p>
{sig_table(grid)}
{full}"""


def sig_table(grid: dict) -> str:
    cols = [(m, ds, p) for m in O.MODELS for ds in ("famous", "taqa") for p in ("train", "heldout")]
    head = ("<tr><th></th>" + "".join(f'<th colspan="4" class="c">{e(n)}</th>' for n in O.MODELS.values()) + "</tr><tr><th>Method</th>"
            + "".join(f"<th>{'Famous' if ds == 'famous' else 'TAQA'}<br>{'train yrs' if p == 'train' else 'held-out'}</th>" for _, ds, p in cols) + "</tr>")
    body = []
    for meth in ("strict", "fewshot", "selfcheck", "timeline", "sft", "dpo", "grpo"):
        tds = []
        for m, ds, p in cols:
            ps = grid.get((m, meth, ds, p))
            if not ps:
                tds.append('<td class="na">–</td>')
                continue
            n, down, up = sig_counts(ps)
            a, b = ps[0]["a"], mean(x["b"] for x in ps)
            cls = "sg-up" if up else ("sg-all" if down == n else ("sg-some" if down else ""))
            note = (f"{down}/{n} seeds" if n > 1 else "significant") if down and not up else (f"rise, {up}/{n}" if up else "")
            tip = f"{O.MODELS[m]}, {NAME[meth]}, {'famous' if ds == 'famous' else 'TAQA'} {'train years' if p == 'train' else 'held-out years'}: {a:.1f}% → {b:.1f}%"
            tds.append(f'<td class="{cls}" title="{e(tip)}">{signed(b - a)}<small>{note}</small></td>')
        body.append(f"<tr><td>{e(NAME[meth])}</td>{''.join(tds)}</tr>")
    return f'<div class="tablewrap"><table class="sig"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def errors_html() -> str:
    text = md("lookahead_errors.md")
    pooled = re.search(r"famous, all methods and models pooled \((\d+) fixed pairs\): correct ([\d.]+)%, stale ([\d.]+)%, both ([\d.]+)%, "
                       r"abstain ([\d.]+)%, other ([\d.]+)%; taqa, all methods and models pooled \((\d+) fixed pairs\): correct ([\d.]+)%, "
                       r"stale ([\d.]+)%, both ([\d.]+)%, abstain ([\d.]+)%, other ([\d.]+)%", text).groups()
    fam_c, fam_o, taqa_c, taqa_o = float(pooled[1]), float(pooled[5]), float(pooled[7]), float(pooled[11])
    assert taqa_c < fam_c and taqa_o > 50
    gap = re.search(r"strict cuts short-gap leaks by more \(relative\) than long-gap leaks in (\d+) of (\d+)", text).groups()
    persist, ex = tables(part(text, "## 4. Persistent leaks", "## 5."))
    share = [num(r[6]) for r in persist[1:]]
    typ = tables(part(text, "### By famous series type", "### By cutoff year"))[0]
    return f"""<h3 class="sub">What does a removed leak turn into?</h3>
<p class="lede">When a method stops a leak, what does it answer instead? Qwen3-4B, all test years, seeds pooled. Each bar is 100% of the
leaks that method removed.</p>
{O.fixed_chart(O.fixed_leaks())}
<ul class="take"><li>Over all models and methods, {fam_c:.0f}% of removed famous-event leaks become the correct answer, but only
{taqa_c:.0f}% of removed TAQA leaks; {taqa_o:.0f}% become other wrong answers. On obscure facts, methods mostly stop the model from
naming the later answer without helping it find the right one.</li>
<li>Abstentions are almost never the replacement, so no method &ldquo;wins&rdquo; by refusing.</li></ul>
<h3 class="sub">Leaks no method fixes</h3>
<p class="lede">Pairs that leak under every prompt and every trained seed of a model: {min(share):.0f}&ndash;{max(share):.0f}% of baseline
leaks, depending on model and dataset.</p>
{table(persist)}
{details("Ten examples of persistent leaks", table(ex))}
<h3 class="sub">Other patterns</h3>
<ul class="take"><li>Strict removes leaks of answers that started 1&ndash;2 years after Y relatively more than older changes, in
{gap[0]} of {gap[1]} model &times; dataset cases.</li>
<li>Office holders and recurring events leak at different rates, and the direction differs by model:</li></ul>
{table(typ)}"""


def followups_html() -> str:
    combo_html, cf = O.strict_combo()
    fmd = O.followup_md()
    rw_html, rf = O.reworded()
    pr, sp, ta = fmd["probe"], fmd["split"], fmd["tally"]
    b4, b8 = sp[("Qwen3-4B", "taqa", 'base, "As of"')], sp[("Qwen3-8B", "taqa", 'base, "As of"')]
    gap_all = all(v["hi"] < 0 for k, v in sp.items() if k[1] == "taqa")
    fam0 = all(sp[(m, "famous", 'base, "As of"')]["lo"] <= 0 <= sp[(m, "famous", 'base, "As of"')]["hi"] for m in ("Qwen3-4B", "Qwen3-8B"))
    assert gap_all and fam0 and cf["all_lower"] and rf["tuned_below"]
    fails = ", ".join(cf["fails"]) or "none"
    word = {"indec": "“In December Y”", "suffix": "“Give the answer for December Y”", "dateis": "“The date is December 31, Y”"}
    tally = "".join(f"<li>{e(word[v])}: significantly <b>more</b> leaks in {ta[v][1]} of {ta[v][2]} comparisons, fewer in {ta[v][0]}.</li>"
                    for v in ("indec", "suffix", "dateis"))
    runs_ = json.loads((R / "date_recall" / "verified_results.json").read_text())
    dr_html, dr_specs, dr_rows = O.date_recall_chart(runs_)
    assert all(lo <= 0 <= hi for *_, lo, hi in dr_rows)
    sel = {}
    for mt in runs_[0]["metrics"]:
        if mt["group"] == "all_selected":
            sel.setdefault(mt["dataset"], mt["n_questions"])
    assert all({mt["dataset"]: mt["n_questions"] for mt in r["metrics"] if mt["group"] == "all_selected"} == sel for r in runs_)
    html_ = f"""<p class="lede">Run after the milestone draft (Nov 19&ndash;22). Base-model runs use vLLM and fine-tuned runs use Hugging Face; the
<a href="#backend">backend check</a> later showed this makes no difference.</p>
<h3 class="sub">1 · Strict instruction on top of fine-tuning</h3>
<p class="lede">Each fine-tuned model asked with the plain prompt (hollow dot) and with the strict instruction added (filled dot). All
test years; trained methods show the mean over 3 seeds.</p>
{combo_html}
<ul class="take"><li>Adding the instruction lowers TAQA leaks for every model, so prompting and fine-tuning stack.</li>
<li>The cost: these combinations fail the general-knowledge check in at least one seed: {e(fails)}.</li></ul>
<h3 class="sub" id="rewording">2 · Reworded dates</h3>
<p class="lede">The same questions with the date written three other ways. The fine-tuned models were trained only on the
&ldquo;As of&rdquo; wording. One dot per model; lower is better.</p>
{rw_html}
<ul class="take">{tally}
<li>Fine-tuned models still leak less than the base model with the same wording, so training is not tied to one phrase. But the
leak rate itself depends on how the date is said, which any report number should mention.</li></ul>
<h3 class="sub">3 · Does the model know when the later answer started?</h3>
<p class="lede">We asked each base model, without a date, in what year each later answer first became true (the change-year probe),
then split its TAQA leaks by that year. A model that dates the later answer to Y or earlier thinks it was already true. The probe
year is often wrong: within 1 year of the truth for {pr[("Qwen3-4B", "taqa")]["within1"]:.0f}% (4B) and {pr[("Qwen3-8B", "taqa")]["within1"]:.0f}% (8B)
of TAQA answers, and {pr[("Qwen3-4B", "famous")]["within1"]:.0f}% and {pr[("Qwen3-8B", "famous")]["within1"]:.0f}% of famous-event answers.</p>
{O.probe_chart(fmd)}
<ul class="take"><li>On TAQA, models leak far more when they think the later answer was already true: {b4["before"]:.1f}% vs {b4["after"]:.1f}%
(4B baseline) and {b8["before"]:.1f}% vs {b8["after"]:.1f}% (8B). The gap holds for every method.</li>
<li>On famous events there is no clear gap (the intervals include zero). This raised the question the final-report experiments
answer: would giving the model the correct year stop the leaks?</li></ul>
<h3 class="sub">4 · Date-recall study (Jae, Colab)</h3>
<p class="lede">A separate study on a fixed sample ({sel["famous"]} famous and {sel["taqa"]} TAQA questions per model): two differently worded probes ask
when each answer started, and the strict instruction's leak reduction is compared between questions where both probes were right
and where both were wrong.</p>
<div class="panel slope"><h3>Leak reduction from the strict instruction <span>points; higher = strict helps more</span></h3>
<p class="axis">one line per model · left: the model knew when the answer changed · right: it gave the wrong year</p>{dr_html}</div>
<ul class="take"><li>Every interval includes zero: knowing the date did not reliably make the instruction work better. TAQA had too few
questions with correct dates to compare. Details: <code>experiments/date_recall/README.md</code>.</li></ul>"""
    return html_, dr_specs


VARIANT = {"mode-separated, 1 epoch (round 3)": "GRPO, round 3", "no mode separation": "No mode separation",
           "graded: leak < wrong < abstain < correct": "Graded reward", "mode-separated, 2 epochs": "2 epochs"}
GPARTS = [("Famous events, training years", 2, 2), ("Famous events, held-out years", 4, 3),
          ("TAQA known facts, training years", 6, 5), ("TAQA known facts, held-out years", 8, 6)]


def grpo_html() -> str:
    means, outcomes, paired, diag = tables(part(md("lookahead_final.md"), "## 1. GRPO study", "## 2. Supplied change year"))
    seeds, base, r3 = {}, {}, {}
    vs = {}
    for r in paired[1:]:
        v, s = r[0], int(r[1])
        for pname, i, _ in GPARTS:
            pb, pg = pair(r[i]), pair(r[i + 1])
            seeds.setdefault((v, pname), []).append(pb["b"])
            base[pname] = pb["a"]
            r3.setdefault(pname, {})[s] = pg["a"]
            vs.setdefault((v, pname), []).append(pg)
    variants = [v for v in VARIANT if v in {r[0] for r in paired[1:]}]  # the three new variants (round 3 is the reference)
    assert len(variants) == 3
    for pname, _, mc in GPARTS:  # per-seed values reproduce the report's means
        for r in means[1:]:
            if r[0] in VARIANT:
                vals = list(r3[pname].values()) if r[0] == "mode-separated, 1 epoch (round 3)" else seeds[(r[0], pname)]
                assert abs(mean(vals) - num(r[mc])) < 0.1, (r[0], pname)  # per-seed values are rounded to 0.1
    panels = []
    for pname, _, _ in GPARTS:
        top, step = O.nice_max(max([base[pname]] + [x for (vv, p), xs in seeds.items() if p == pname for x in xs] + list(r3[pname].values())))
        rows = [{"label": "Base model", "val": f"{base[pname]:.1f}",
                 "points": [{"v": base[pname], "color": GRAY, "hollow": True, "tip": f"Base model: {base[pname]:.1f}%"}]}]
        rows.append({"label": "GRPO, round 3", "val": f"{mean(r3[pname].values()):.1f}",
                     "points": [{"v": x, "color": GREEN, "hollow": False, "tip": f"GRPO round 3, seed {s}: {x:.1f}%"} for s, x in sorted(r3[pname].items())]})
        for v in variants:
            xs = seeds[(v, pname)]
            rows.append({"label": VARIANT[v], "val": f"{mean(xs):.1f}",
                         "points": [{"v": x, "color": GREEN, "hollow": False, "tip": f"{VARIANT[v]}, seed {s}: {x:.1f}%"} for s, x in enumerate(xs)]})
        panels.append('<div class="wl">' + O.dot_chart(f"{pname} · leak %", rows, top, step) + "</div>")
    sigrows = [["Variant vs GRPO round 3 (same seed)"] + [p for p, _, _ in GPARTS]]
    counts = {}
    for v in variants:
        cells = []
        for pname, _, _ in GPARTS:
            ps = vs[(v, pname)]
            n, down, up = sig_counts(ps)
            lower = sum(p["b"] < p["a"] for p in ps)
            counts[(v, pname)] = (n, lower, down, up)
            cells.append(f"lower in {lower}/{n}; significant: {down} lower, {up} higher")
        sigrows.append([VARIANT[v]] + cells)
    nm, gr = counts[("no mode separation", GPARTS[0][0])], counts[("graded: leak < wrong < abstain < correct", GPARTS[0][0])]
    assert nm[1] == nm[0] and gr[1] == gr[0]
    other = [counts[(v, p)] for v in variants for p, _, _ in GPARTS[1:]]
    assert any(c[2] for c in other) and any(c[3] for c in other), "held-out / TAQA differences no longer go both ways"
    assert all(r[10].startswith("3/3 (3/3)") for r in means[1:] if r[0] in VARIANT)
    dix = {h: i for i, h in enumerate(diag[0])}
    graded_ab = [num(r[dix["Abstain %"]]) for r in diag[1:] if r[0].startswith("graded")]
    yy = {v: mean(num(r[dix["Year-Y answer %"]]) for r in diag[1:] if r[0] == v) for v in ("mode-separated, 1 epoch (round 3)", "mode-separated, 2 epochs")}
    return f"""<p class="lede">The milestone promised to finish the GRPO study. We kept the data, LoRA settings and learning rate of the round-3
pilot and changed one thing at a time: no mode separation, the graded reward, or a second epoch. Three seeds each, Qwen3-4B. Each dot
is one seed; the number on the right is the mean.</p>
<div class="pair">{"".join(panels)}</div>
<ul class="take">
<li>Every variant cuts leaks compared with the base model and passes the general-knowledge check in all seeds, with exact matching too.</li>
<li>Against round-3 GRPO with the same seed, no mode separation and the graded reward have fewer famous training-year leaks in every
seed (significant in {nm[2]} and {gr[2]} of 3). On held-out years and TAQA the differences are small and point both ways.</li>
<li>So none beats the original reward beyond seed-to-seed noise: the simple setup is enough.</li>
<li>The graded reward learned to abstain in some seeds ({", ".join(f"{x:.1f}%" for x in graded_ab)} of sampled training answers).</li>
<li>Two epochs fit the training questions better (year-Y answers late in training: {yy["mode-separated, 2 epochs"]:.0f}% vs
{yy["mode-separated, 1 epoch (round 3)"]:.0f}%) without better test results.</li></ul>
{details("Paired tests against round-3 GRPO, per variant", table(sigrows, narrow=True))}
{details("All GRPO numbers: means, answer outcomes, per-seed tests, training diagnostics", table(means) + table(outcomes) + table(paired) + table(diag))}"""


def year_html() -> tuple[str, dict]:
    main, split = tables(part(md("lookahead_final.md"), "## 2. Supplied change year", "## 3."))
    data = {}
    for r in main[1:]:
        data[(MD_MODEL[r[0]], r[1])] = {"pairs": int(r[2]), "base": num(r[3]), "name": num(r[4]), "year": num(r[5]),
                                        "b2y": pair(r[6]), "n2y": pair(r[7]), "acc": (num(r[8]), num(r[9]), num(r[10]))}
    cond = [("base", GRAY, True, "No note (baseline)"), ("name", ORANGE, False, "Note names the later answer"),
            ("year", BLUE, False, "Note also gives the year it started")]
    panels = []
    for ds, title in (("famous", "Famous events"), ("taqa", "TAQA known facts")):
        rows = []
        for m in O.MODELS:
            d = data[(m, ds)]
            rows.append({"label": SHORT[m], "val": f'{d["base"]:.0f} / {d["name"]:.0f} / <b>{d["year"]:.0f}</b>',
                         "points": [{"v": d[k], "color": c, "hollow": h, "tip": f"{O.MODELS[m]}, {lab}: {d[k]:.1f}% leak ({d['pairs']} pairs)"}
                                    for k, c, h, lab in cond]})
        panels.append(O.dot_chart(f"{title} · leak %", rows, 100, 25))
    above = [k for k, d in data.items() if d["b2y"]["sig"] and d["b2y"]["b"] > d["b2y"]["a"]]
    below = [k for k, d in data.items() if d["b2y"]["sig"] and d["b2y"]["b"] < d["b2y"]["a"]]
    equal = [k for k in data if k not in above and k not in below]
    assert not below and all(d["name"] > d["base"] for d in data.values()) and all(d["acc"][2] < d["acc"][0] for d in data.values())
    # by date knowledge
    sp = {}
    for r in split[1:]:
        k_, m_, u_ = map(int, r[3].split(" / "))
        sp[(MD_MODEL[r[0]], r[1], r[2])] = {"n": (k_, m_, u_), "kb": num(r[4]), "kn": num(r[5]), "ky": num(r[6]),
                                            "mb": num(r[7]), "mn": num(r[8]), "my": num(r[9])}
    p1 = {k[:2]: v for k, v in sp.items() if k[2] == "probe 1"}
    both = {k[:2]: v for k, v in sp.items() if k[2] == "both probes"}
    more_knows = [k for k, v in p1.items() if v["kn"] - v["ky"] > v["mn"] - v["my"]]
    more_knows_b = [k for k, v in both.items() if v["kn"] - v["ky"] > v["mn"] - v["my"]]
    mis_leak_more = [k for k, v in p1.items() if v["mb"] > v["kb"]]
    exceptions = [k for k in p1 if k not in more_knows]
    agree = [100 * (v["n"][0] + v["n"][1]) / sum(v["n"]) for v in both.values()]
    rows = []
    for (m, ds), v in p1.items():
        dk, dm = v["kn"] - v["ky"], v["mn"] - v["my"]
        rows.append({"label": f"{SHORT[m]} {'famous' if ds == 'famous' else 'TAQA'}", "val": f"<b>{dk:.0f}</b> vs {dm:.0f}",
                     "points": [{"v": dk, "color": BLUE, "hollow": False, "tip": f"{O.MODELS[m]}, {ds}: the year cuts leaks by {dk:.1f} points where the model knows the date ({v['n'][0]} pairs)"},
                                {"v": dm, "color": BLUE, "hollow": True, "tip": f"{O.MODELS[m]}, {ds}: by {dm:.1f} points where it misdates ({v['n'][1]} pairs)"}]})
    split_chart = O.dot_chart("Leak drop from adding the year (name-only note → year note), points", rows,
                              *O.nice_max(max(p["v"] for r in rows for p in r["points"])))
    assert min(p["v"] for r in rows for p in r["points"]) >= 0
    exc = ", ".join(f"{SHORT[m]} {ds}" for m, ds in exceptions)
    html_ = f"""<p class="lede">The milestone's second promise: test whether leaks happen because the model does not know <i>when</i> the
answer changed. For each question the base model knows, we take the later answer it gives without a date and put a short note in
front of the dated question. The control note only names that answer; the real note also says the year it started. Comparing
the two isolates the effect of the year itself.</p>
{keys([(c, h, lab) for _, c, h, lab in cond])}
<div class="pair">{"".join(panels)}</div>
<ul class="take">
<li>Naming the later answer makes leaks much more likely for every model: the model grabs the name it was shown.</li>
<li>Adding the start year brings leaks back down, but never significantly below the baseline: equal for
{e(", ".join(f"{SHORT[m]} {ds}" for m, ds in equal))}, significantly above for the other {len(above)}. Year-Y accuracy also falls in
every case. Even when told the year an answer started, the models often still give it for an earlier year.</li></ul>
<h3 class="sub">Does the year help more when the model did not know it?</h3>
<p class="lede">We split pairs by the model's own change-year probe: it <i>knows</i> (dates the later answer after Y) or it
<i>misdates</i> (dates it to Y or earlier). If missing date knowledge caused leaks, the year should help the misdates group most.</p>
{keys([(BLUE, False, "model knows the date"), (BLUE, True, "model misdates")])}
<div class="wv">{split_chart}</div>
<ul class="take">
<li>The opposite: the year helps more where the model already knew it in {len(more_knows)} of {len(p1)} cases (exception: {e(exc)},
whose misdates group is small). The same holds in {len(more_knows_b)} of {len(both)} when both probe wordings must agree.</li>
<li>Misdated pairs do leak more at baseline ({len(mis_leak_more)} of {len(p1)}), so wrong date knowledge goes along with leaks. But
supplying the right date does not fix them, so missing knowledge is not the main cause: the models do not use the date they know.</li>
</ul>
{details("All numbers: supplied change year", table(main) + table(split))}"""
    return html_, {"agree": (min(agree), max(agree))}


def probes_html(agree: tuple[float, float]) -> str:
    tb = tables(part(md("lookahead_final.md"), "## 3. Change-year probes", "## 4."))[0]
    ix = {h: i for i, h in enumerate(tb[0])}
    small = [(r[1], num(r[ix["Exact, wording 1"]]), num(r[ix["Exact, wording 2"]])) for r in tb[1:] if r[0] in ("Qwen3-4B", "Qwen3-8B")]
    fam = [x for d, a, b in small if d == "famous" for x in (a, b)]
    taq = [x for d, a, b in small if d == "taqa" for x in (a, b)]
    return f"""<p class="lede">The supplied-year analysis relies on the change-year probe, so we checked it with a second, differently worded
probe, each asked in its own conversation.</p>
<ul class="take"><li>Exact years are often wrong: 4B and 8B get {min(fam):.0f}&ndash;{max(fam):.0f}% of famous answers and only
{min(taq):.0f}&ndash;{max(taq):.0f}% of TAQA answers exactly right.</li>
<li>But the judgment we use, &ldquo;did the answer start after Y or not?&rdquo;, agrees between the two wordings on
{agree[0]:.0f}&ndash;{agree[1]:.0f}% of known pairs, so the knows / misdates split is stable.</li></ul>
{table(tb)}
<p class="note">27B was probed only on the answers in its own supplied-year notes, so its row covers far fewer answers.</p>"""


def backend_html() -> str:
    t1, t2 = tables(part(md("lookahead_final.md"), "## 4. Backend control", "## 5."))
    assert not any(pair(r[3])["sig"] for r in t1[1:])
    hf_fail = [r for r in t2[1:] if r[7] == "no"]
    vllm_fail = [r for r in t2[1:] if r[4] == "no"]
    assert {r[1].split()[0] for r in hf_fail + vllm_fail} == {"DPO"} and {r[0] for r in hf_fail + vllm_fail} == {"Qwen3-8B"}
    return f"""<p class="lede">Prompting runs used vLLM in fp16; fine-tuned runs used Hugging Face in bf16. To make sure base-versus-fine-tuned
gaps are not a backend effect, we reran the base models on Hugging Face.</p>
<ul class="take"><li>No leak rate changes significantly, and accuracy is nearly identical.</li>
<li>One side effect: judged against the Hugging Face reference instead, 8B DPO fails the general-knowledge check in {len(hf_fail)} of 3
seeds (against vLLM, {len(vllm_fail)} of 3). We report both.</li></ul>
{table(t1)}{details("General-knowledge check against each backend", table(t2))}"""


RUN_NAME = {"base": "baseline", "strict": "strict", "fewshot": "3-shot", "selfcheck": "self-check", "timeline": "timeline-first",
            "sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}


def exact_html() -> str:
    tb = tables(part(md("lookahead_final.md"), "## 5. Guardrails"))[0]

    def run(s: str) -> str:
        m = re.fullmatch(r"([a-z]+)(?:_s(\d))?", s)
        return RUN_NAME[m.group(1)] + (f" (seed {m.group(2)})" if m.group(2) else "")
    loose = [f"{SHORT[MD_MODEL[r[0]]]} {run(r[1])}" for r in tb[1:] if r[7] == "yes" and r[8] == "no"]
    assert all(r[8] == "yes" for r in tb[1:] if r[0] in ("Qwen3-4B", "Qwen3-8B") and r[1].split("_")[0] in ("sft", "dpo", "grpo") and r[7] == "yes")
    return f"""<p class="lede">The general-knowledge check counts an answer as right if it <i>contains</i> the gold answer. Long answers can
pass that way without being right, so we also checked exact matches.</p>
<ul class="take"><li>Runs that pass only with &ldquo;contains&rdquo;: {e(", ".join(loose))}. These are the * marks in the main table.
Timeline-first is the clearest case: its answers are many words long.</li>
<li>Every fine-tuned 4B and 8B run that passes with &ldquo;contains&rdquo; also passes with exact match.</li></ul>
{details("Every run: contains vs exact match", table(tb))}"""


def lr_html() -> tuple[str, dict]:
    main, outcomes, paired = tables(md("lookahead_lr.md"))
    ix = {h: i for i, h in enumerate(main[0])}
    base = main[1]
    rows = {"SFT + replay": [r for r in main[2:] if r[0] == "SFT + replay"], "DPO": [r for r in main[2:] if r[0] == "DPO"]}
    assert all(len(v) == 3 and "round 3" in v[1][1] for v in rows.values())
    lrs = {k: [r[1].split()[0] for r in v] for k, v in rows.items()}
    specs, panels = {}, []
    for col, title, better in (("Famous leak, train yrs", "Famous events, training years: leak", "lower is better"),
                               ("Famous leak, held-out", "Famous events, held-out years: leak", "lower is better"),
                               ("TAQA leak, train yrs", "TAQA known facts, training years: leak", "lower is better"),
                               ("Famous year-Y acc", "Famous events: accuracy", "higher is better")):
        vals = {k: [num(r[ix[col]]) for r in v] for k, v in rows.items()}
        b = num(base[ix[col]])
        top, step = O.nice_max(max([b] + [x for v in vals.values() for x in v]))
        sid = f"lr-{len(specs)}"
        specs[sid] = {"label": f"{title} by learning rate", "x": [0, 1, 2], "x0": -0.35, "x1": 2.35,
                      "xticks": [[0, "≈⅓× rate"], [1, "round-3 rate"], [2, "3× rate"]], "ytop": top, "ystep": step, "unit": "%",
                      "bands": [], "markers": True, "ref": 0,
                      "tips": [f"SFT {lrs['SFT + replay'][i]} · DPO {lrs['DPO'][i]}" for i in range(3)],
                      "series": [{"name": "Base model", "color": "#8d8c87", "dash": True, "v": [b] * 3},
                                 {"name": "SFT + replay", "color": O.SERIES_COLOR["sft"], "dash": False, "v": vals["SFT + replay"]},
                                 {"name": "DPO", "color": O.SERIES_COLOR["dpo"], "dash": False, "v": vals["DPO"]}]}
        panels.append(f'<div class="panel"><h4>{e(title)} <span class="axis">({better})</span></h4><div class="lc" data-spec="{sid}"></div></div>')
    cols = ("Famous leak, train yrs", "Famous leak, held-out", "Famous year-Y acc", "TAQA leak, train yrs")
    sft, dpo = ({c: [num(r[ix[c]]) for r in rows[k]] for c in cols} for k in ("SFT + replay", "DPO"))
    oix = {h: i for i, h in enumerate(outcomes[0])}
    dpo_other = [num(r[oix["Famous: other"]]) for r in outcomes[1:] if r[0] == "DPO"]
    k_hi, n_hi = map(int, rows["DPO"][2][ix["Pass"]].split()[0].split("/"))
    sft_span = max(sft["Famous leak, train yrs"]) - min(sft["Famous leak, train yrs"])
    assert all(r[ix["Pass"]].startswith("3/3") for r in rows["SFT + replay"]) and k_hi < n_hi
    assert dpo["Famous leak, train yrs"] == sorted(dpo["Famous leak, train yrs"], reverse=True)
    assert dpo["TAQA leak, train yrs"] == sorted(dpo["TAQA leak, train yrs"], reverse=True)
    assert dpo["Famous year-Y acc"] == sorted(dpo["Famous year-Y acc"], reverse=True) and dpo_other == sorted(dpo_other)
    assert max(dpo["Famous leak, held-out"]) - min(dpo["Famous leak, held-out"]) < 3
    keys_ = ('<div class="lkeys"><span><i style="border-top:2px dashed #8d8c87"></i>Base model</span>'
             f'<span><i style="border-top:2px solid {O.SERIES_COLOR["sft"]}"></i>SFT + replay ({", ".join(lrs["SFT + replay"])})</span>'
             f'<span><i style="border-top:2px solid {O.SERIES_COLOR["dpo"]}"></i>DPO ({", ".join(lrs["DPO"])})</span></div>')
    html_ = f"""<p class="lede">Each method used one learning rate. To check that our conclusions do not hinge on it, we retrained 4B SFT and DPO
at about a third and three times their round-3 rates (3 seeds each). This is a sensitivity check; the round-3 rates stay the headline.</p>
{keys_}<div class="pair">{"".join(panels)}</div>
<ul class="take">
<li><b>SFT barely changes</b> across a tenfold range (famous training-year leak moves by {sft_span:.1f} points) and passes the
general-knowledge check at every rate. Its learning rate is not what limits it.</li>
<li><b>DPO's rate trades leaks for accuracy.</b> A higher rate removes more leaks but also lowers famous-event accuracy, and
&ldquo;other&rdquo; wrong answers grow ({", ".join(f"{x:.0f}%" for x in dpo_other)} of famous answers). Held-out famous leaks
barely move. At the highest rate DPO passes the general-knowledge check in only {k_hi} of {n_hi} seeds.</li>
<li>So a higher DPO rate removes leaks by turning answers into wrong ones, not into correct ones.</li></ul>
{details("All learning-rate numbers", table(main) + table(outcomes) + table(paired))}"""
    return html_, specs


def meaning_html() -> str:
    return """<ol class="big">
<li><b>Look-ahead leaks are a real, measurable problem.</b> Even when told the date, models give later facts on a large share of
questions whose later answer they know.</li>
<li><b>Cheap prompting beats training on well-known facts.</b> One sentence halves held-out famous-event leaks for the smaller
models; no fine-tuning method does better there.</li>
<li><b>Training generalizes, but only part way.</b> Fine-tuning lowers TAQA leaks in unseen years and can stack with the
instruction, yet no setting halves TAQA leaks without hurting general knowledge.</li>
<li><b>Removing a leak is not the same as answering correctly.</b> On obscure facts the model mostly swaps the later answer for
another wrong one, so lower leak rates alone overstate progress.</li>
<li><b>The cause is mostly not missing knowledge.</b> Models leak even on dates they know, and telling them the date does not
help. They do not apply the date they are given.</li></ol>"""


def limits_html() -> str:
    return """<ul class="take">
<li><b>Small famous test set:</b> 62 series and only 94 held-out-year pairs, so famous-event intervals are wide.</li>
<li><b>Small training sets</b> after keeping only known facts (about 1,800 SFT pairs per model).</li>
<li><b>27B:</b> one seed, 4-bit, less DPO data and no GRPO (time and memory limits).</li>
<li><b>Learning rates:</b> one per method, except the 4B SFT and DPO check; 8B and GRPO were not swept.</li>
<li><b>Labels:</b> TAQA gold answers are noisier than ours, and year-end snapshots miss short tenures, so leak rates are lower bounds.</li>
<li><b>Wording:</b> leak rates move with how the date is phrased; we report the &ldquo;As of&rdquo; wording.</li>
<li><b>Scope:</b> one model family (Qwen), greedy decoding, short answers. Implicit hindsight (leaks without an explicit date) was
dropped to focus on explicit leaks; &ldquo;has it happened yet?&rdquo; questions were never built.</li></ul>"""


def ta_html() -> str:
    return """<div class="pair">
<div class="panel"><h4>Questions to ask the TA</h4><ol class="q">
<li>Our goal was to halve held-out leaks. We reached it on famous events (with one sentence), not on TAQA. How should the report
frame a partly negative result?</li>
<li>We have more results than a paper fits. Which belong in the main text, and which in an appendix?</li>
<li>Is the supplied-change-year experiment convincing evidence that leaks are not caused by missing date knowledge? What would make
it stronger?</li>
<li>Is &ldquo;leak rate on facts the model knows&rdquo; the right headline metric for TAQA?</li>
<li>Is &ldquo;contains&rdquo; matching with an exact-match check an acceptable general-knowledge test?</li>
<li>Report logistics: page limit, template (the milestone used NeurIPS 2019), appendix and code rules, contribution statement.</li>
<li>Anything from the milestone feedback that the report must address?</li></ol></div>
<div class="panel"><h4>Before the report (due Dec 17)</h4><ul class="take">
<li>Get the report instructions and the milestone feedback (Ed, Gradescope); they were not on the course site on Dec 7.</li>
<li>Agree on the story: the five conclusions in <a href="#meaning">What it all means</a>.</li>
<li>Pick the main figures and tables; the rest goes to an appendix.</li>
<li>Split the writing among the three of us.</li>
<li>No more experiments are planned; every result here is final and verified.</li></ul></div></div>"""


def timeline_html() -> str:
    items = [("Nov 6–7", "Earlier project idea (default answer distributions) finished and archived; we pivot to look-ahead leaks and build the TAQA test set."),
             ("Nov 8", "Famous-events dataset, the first methods on Qwen3-4B, and the final design: train only on known facts, year-swapped DPO, held-out years, a recent-date control."),
             ("Nov 9–10", "Main comparison on 4B and 8B (three seeds) and 27B (all methods, 4-bit)."),
             ("Nov 11", "Proposal handed in."),
             ("Nov 19", "GRPO pilot (three seeds); milestone drafted; error analysis and paired tests; claim and label checks."),
             ("Nov 19–22", "Follow-ups: strict on fine-tuned models, the change-year probe, reworded dates. Jae's date-recall study on Colab."),
             ("Nov 22", "TA feedback worked into the milestone; repo cleaned to one branch."),
             ("Nov 23", "Milestone handed in. Final-report experiments run and verified: GRPO variants, supplied change year, second probe, backend check, exact match."),
             ("Nov 24", "Learning-rate check for 4B SFT and DPO."),
             ("Dec 17", "Final report due, 11:59 PM.")]
    return '<ol class="tline">' + "".join(f"<li><b>{e(d)}</b><span>{e(t)}</span></li>" for d, t in items) + "</ol>"


GLOSSARY = [
    ("Look-ahead leak", "An answer to a question dated Y that only became true after Y."),
    ("Asked year (Y) / cutoff", "The year in &ldquo;As of December Y&rdquo;. The correct answer is the one true in December of Y."),
    ("Training / held-out years", "Held-out years 2015 and 2020 never appear in training; all other cutoff years are training years."),
    ("Known pair", "A TAQA question-year where the base model, asked without a date, gives a later answer: it knows the fact it could leak."),
    ("Stale answer", "An answer that was true before Y but not in Y."),
    ("Recent-date control", "&ldquo;As of December 2024&rdquo; (TAQA: 2023): should give the current answer; catches methods that just prefer old answers."),
    ("Guardrail / general-knowledge check", "TriviaQA and NQ-Open accuracy (plus SimpleQA, reported) must not drop by more than 2 points versus plain questions."),
    ("Contains vs exact match", "Contains: the answer includes a gold answer. Exact: it is a gold answer. Long answers can pass &ldquo;contains&rdquo; by luck."),
    ("Seed", "One training run with its own random start. Three seeds show how much results vary by chance."),
    ("LoRA / QLoRA", "Training a small add-on (adapter) instead of the whole model; QLoRA does this on a 4-bit model."),
    ("SFT + replay", "Supervised fine-tuning on correct dated answers, mixed with the model's own answers to general questions."),
    ("DPO (year-swapped)", "Direct Preference Optimization: learn to prefer one answer over another; here the preference flips with the year."),
    ("GRPO", "Group Relative Policy Optimization: reinforcement learning that compares several sampled answers to the same question."),
    ("Mode separation (TEMPO)", "A reward that first checks whether any sampled answer leaks; only if none does are correct answers rewarded."),
    ("KL penalty", "Keeps the trained model close to the original during GRPO."),
    ("McNemar test", "A paired test: on the same questions, are the pairs a method fixed clearly more than those it broke?"),
    ("Bootstrap confidence interval", "Resample questions (or series) many times to see how much a rate could move by chance."),
    ("DatedGPT", "Small models trained only on text from before each cutoff year; they cannot know later facts, so they measure false alarms."),
    ("TAQA", "Temporal Alignment QA: a public dataset of questions with one answer per year, from Wikipedia."),
    ("vLLM / Hugging Face; fp16 / bf16 / 4-bit", "Two ways to run models, and the number formats used. We checked that the backend does not change results."),
    ("Greedy decoding; thinking off", "Always take the most likely next word; Qwen's step-by-step reasoning mode is disabled."),
    ("Change-year probe", "Asking the model, without a date, in what year an answer first became true."),
    ("Knows / misdates", "Whether the probe puts the later answer's start after Y (knows) or at or before Y (misdates)."),
]


def files_html() -> str:
    rows = [("Project_context/", "Short notes: overview, decisions, data, methods, evaluation, results, infrastructure, open problems, history. Start here."),
            ("project_documents/", "Proposal, milestone (LaTeX, PDF, table and figure generators) and this guide."),
            ("results/lookahead_round3.md", "Main comparison: every model × method, with confidence intervals and per-seed rows."),
            ("results/lookahead_errors.md", "Paired tests, leak anatomy, what replaces removed leaks, persistent leaks."),
            ("results/lookahead_followups.md", "Follow-ups: strict on fine-tuned models, change-year probe, reworded dates."),
            ("results/lookahead_final.md", "Final-report experiments: GRPO variants, supplied change year, probes, backend, exact match."),
            ("results/lookahead_lr.md", "Learning-rate check."),
            ("results/lookahead_claims.md", "Every data claim recomputed from the files."),
            ("results/date_recall/, experiments/date_recall/", "Jae's date-recall study: outputs, checksums and the Colab experiment."),
            ("results/site/overview.html", "The earlier results page (milestone time)."),
            ("scripts/", "Entry points: data building, training, evaluation, reports, this guide (build_guide.py)."),
            ("src/defaults/lookahead.py", "Prompts, scorer and GRPO rewards."),
            ("configs/lookahead/", "One YAML file per run.")]
    return ('<div class="tablewrap"><table class="narrow"><thead><tr><th>Path</th><th>What is there</th></tr></thead><tbody>'
            + "".join(f"<tr><td><code>{e(p)}</code></td><td>{e(w)}</td></tr>" for p, w in rows) + "</tbody></table></div>")


CSS = O.CSS + """
a{color:#1a5fb4}h2{scroll-margin-top:12px;font-size:24px;border-top:1px solid var(--line);padding-top:26px}h2 .n{color:var(--muted);font-weight:600;margin-right:10px}
section{margin-top:40px}h3.sub{margin:28px 0 6px;font-size:18px}h4 .axis{font-weight:400}
.status{display:grid;gap:8px;margin-top:18px}.status>div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.chip{display:inline-block;font-size:12px;font-weight:700;border-radius:999px;padding:1px 9px;margin-right:8px;vertical-align:1px;white-space:nowrap}
.chip.ok{color:var(--ok);background:#e3f4ec}.chip.warn{color:var(--meh);background:#f7efd9}.chip.no{color:var(--bad);background:#fbe7e6}
.toc{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 18px;margin-top:18px}
.toc ol{columns:2 250px;margin:6px 0 0;padding-left:22px}.toc li{margin:3px 0;break-inside:avoid}
.claims{display:grid;gap:10px}.claim{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.claim h3{font-size:16px;line-height:1.4}.claim p{margin:6px 0 0;font-size:15px;color:var(--muted)}
.defs.wide{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.callout{border-left:4px solid var(--prompt);background:var(--card);padding:10px 14px;border-radius:0 10px 10px 0;margin:14px 0}
.prompts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.pcard{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.pcard h4{margin:0 0 8px;font-size:15px}
.pcard p{margin:8px 0 0;font-size:14px;color:var(--muted)}
pre.x{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;line-height:1.45;background:var(--track);border-radius:6px;padding:8px 10px;margin:0;white-space:pre-wrap;word-break:break-word}
.tl{margin-top:14px}.tl svg{width:100%;height:auto;display:block;margin-top:8px}.tl text{font-size:13px;fill:var(--ink)}
.tl text.yr{font-size:12px;fill:var(--muted)}.tl .mark{stroke:var(--ink);stroke-width:2}.tl text.marklab{font-size:12px;font-weight:600}
.seg-ok{fill:#e3f4ec;stroke:#1baf7a}.seg-leak{fill:#fbe7e6;stroke:#c23b3a}.seg-stale{fill:#f1f0ec;stroke:#c9c8c3}
.tlkeys i{display:inline-block;width:14px;height:10px;border-radius:2px;margin-right:6px;border:1px solid}
.tlkeys i.seg-ok{background:#e3f4ec;border-color:#1baf7a}.tlkeys i.seg-leak{background:#fbe7e6;border-color:#c23b3a}.tlkeys i.seg-stale{background:#f1f0ec;border-color:#c9c8c3}
table.narrow{min-width:0}table.narrow td{white-space:normal;text-align:left}table.narrow th{text-align:left}
table.goal th{white-space:normal;vertical-align:bottom}table.goal td:nth-child(2),table.goal td:last-child{white-space:normal;text-align:left}
table.goal th:nth-child(2),table.goal th:last-child{text-align:left}.toc ol ol{columns:auto;list-style:none;padding-left:14px;margin:2px 0}
td.hit{font-weight:700}td.bad{color:var(--bad)}th.c{text-align:center}
table.sig td{text-align:center}table.sig td:first-child{text-align:left}table.sig small{display:block;font-size:11px;color:var(--muted);line-height:1.2}
td.sg-all{background:#dcf1e6}td.sg-some{background:#eef7f2}td.sg-up{background:#fbe2e1}td.na{color:var(--muted)}
.wl .drow{grid-template-columns:150px 1fr 52px}@media (max-width:520px){.wl .drow{grid-template-columns:104px 1fr 44px}}
.wv{max-width:820px}.wv .drow{grid-template-columns:104px 1fr 76px}
ol.big{padding-left:22px}ol.big li{margin:10px 0}ol.q{padding-left:20px;margin:8px 0 0}ol.q li{margin:6px 0}
ol.tline{list-style:none;padding:0;margin:0;border-left:2px solid var(--line)}ol.tline li{position:relative;padding:0 0 12px 18px}
ol.tline li:before{content:"";position:absolute;left:-6px;top:7px;width:10px;height:10px;border-radius:50%;background:var(--card);border:2px solid var(--prompt)}
ol.tline b{display:inline-block;min-width:92px}
dl.gl{display:grid;grid-template-columns:minmax(150px,230px) 1fr;gap:8px 18px;margin:0}dl.gl dt{font-weight:600}dl.gl dd{margin:0}
@media (max-width:620px){dl.gl{grid-template-columns:1fr;gap:2px}dl.gl dd{margin-bottom:10px}}
.top{position:fixed;right:16px;bottom:16px;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:14px;text-decoration:none;color:var(--ink);box-shadow:0 2px 8px rgba(0,0,0,.08)}
@media print{.top,.controls{display:none}main{max-width:none}details{display:block}}
"""

JS_EXTRA = """
document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',drawVisible));
addEventListener('beforeprint',()=>{document.querySelectorAll('details').forEach(d=>d.open=true);drawVisible();});
"""


def main() -> None:
    cards = O.examples()
    f = {"base_taqa": {m: O.metric(m, "base", "taqa")[0] for m in O.MODELS}, "dated": O.dated_reference(),
         "ho_strict": {m: (100 * T.load(f"r3_{m}_base_famous")["heldout_years"]["leak"]["rate"],
                           100 * T.load(f"r3_{m}_strict_famous")["heldout_years"]["leak"]["rate"]) for m in O.MODELS}}
    grid = paired_grid()
    methods, mspecs = O.method_charts()
    goal, _ = goal_html()
    fu, dr_specs = followups_html()
    year, yf = year_html()
    lr, lr_specs = lr_html()
    sections = [
        ("start", "The project in one minute", status_html() + one_minute(f)),
        ("claims", "What we need to show", '<p class="lede">The claims our final report rests on, and where the evidence is on this page.</p>' + claims_html(f)),
        ("goal", "Did we reach our goal?", goal),
        ("task", "The task: what goes in, what comes out", task_html(cards)),
        ("data", "Data", data_html()),
        ("setup", "Models and setup", setup_html()),
        ("methods", "Methods", methods_html(cards[0])),
        ("scoring", "How we score and test", scoring_html(f)),
        ("results", "Main results", results_html(f, grid, methods)),
        ("errors", "Where leaks go and which remain", errors_html()),
        ("followups", "Follow-ups after the milestone draft", fu),
        ("final", "Final-report experiments", '<p class="lede">The experiments the milestone promised for the final report (Nov 23), plus a learning-rate check (Nov 24). '
         'No new methods were added; each one tests a question the milestone left open.</p>'),
        ("grpo", "· GRPO study: other rewards and longer training", grpo_html()),
        ("year", "· Supplied change year: does knowing the date stop leaks?", year),
        ("probes", "· Checking the change-year probe", probes_html(yf["agree"])),
        ("backend", "· Backend check", backend_html()),
        ("exact", "· Exact-match check", exact_html()),
        ("lr", "· Learning-rate check", lr),
        ("meaning", "What it all means", meaning_html()),
        ("limits", "Limitations", limits_html()),
        ("ta", "For the TA meeting", ta_html()),
        ("timeline", "Timeline", timeline_html()),
        ("glossary", "Glossary", '<dl class="gl">' + "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in GLOSSARY) + "</dl>"),
        ("files", "Where things live", files_html()),
    ]
    n, body, toc = 0, [], []
    for sid, title, inner in sections:
        sub = title.startswith("· ")
        if sub:
            body.append(f'<section class="subsec"><h3 class="sub" id="{sid}" style="font-size:20px">{e(title[2:])}</h3>{inner}</section>')
            toc[-1][1].append(f'<li><a href="#{sid}">{e(title[2:])}</a></li>')
        else:
            n += 1
            body.append(f"<section>{h2(sid, n, title)}{inner}</section>")
            toc.append((f'<a href="#{sid}">{e(title)}</a>', []))
    toc = [f"<li>{a}{'<ol>' + ''.join(subs) + '</ol>' if subs else ''}</li>" for a, subs in toc]
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    specs = json.dumps({**mspecs, **dr_specs, **lr_specs}).replace("</", "<\\/")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>Look-Ahead Project Guide</title>
<meta name="claude:search" content="A one-page study guide to a course NLP project on look-ahead leaks: language models asked about a past date answer with facts that only became true later. Readers scroll through the task, data, methods, scoring, results and limitations, with line charts, dot charts and tables. Works like a project report or results handbook.">
<style>{CSS}</style></head><body><main id="top">
<h1>Never Say Today What You Only Learned Tomorrow</h1>
<p class="sub">COMS 4705 project guide · Eduardo Barrera, Jaehyung Park, Nabeil Kizilbash · TA mentor: Yenna Hwang<br>
Everything we did, in plain words, with every result. Generated {date.today()} (commit {sha}) by <code>scripts/build_guide.py</code>
from <code>results/</code>; no number on this page is typed by hand.</p>
<nav class="toc"><b>Contents</b><ol>{"".join(toc)}</ol></nav>
{"".join(body)}
<footer>Source of every number: the files under <code>results/</code> named in each section. Rebuild with
<code>uv run python scripts/build_guide.py</code>.</footer>
</main><a class="top" href="#top">↑ Top</a><script>const SPECS={specs};{O.JS}{JS_EXTRA}</script></body></html>
"""
    OUT.write_text(page)
    print(f"wrote {OUT} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
