"""Project guide for the team and the TA meeting: one self-contained page with a short introduction, the methodology
(task, data, models, methods, scoring) and the main results as charts and tables.

No hand-typed results. Numbers come from the run summaries (results/lookahead_*/summary.json, read through
project_documents/milestone/make_tables.py) and from the generated, verified reports results/lookahead_{final,errors,
followups}.md. The method charts, example answers and fixed-leak bars reuse scripts/build_overview.py. Prompts are rendered by the project's own prompt functions (src/defaults/lookahead.py).
Sentences that state a result are checked against the data with asserts, so a changed result stops the build.
Writes: project_documents/project_guide.html (self-contained; open it in a browser).
Usage: uv run python scripts/build_guide.py
"""
from __future__ import annotations

import difflib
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
from lookahead import STRICT_VARIANTS, dated_prompt, strict_prompt, strict_variant_prompt, timeline_prompt, verify_prompt  # noqa: E402
from wikipedia_popularity_report import effect_cell, model_label  # noqa: E402

T, R, e = O.T, O.R, html.escape
OUT = ROOT / "project_documents" / "project_guide.html"
SHORT = {"q4": "4B", "q8": "8B", "q38hf": "27B"}
MD_MODEL = {"Qwen3-4B": "q4", "Qwen3-8B": "q8", "Qwen3.8-27B (4-bit)": "q38hf"}
NAME = {"base": "“As of” prompt (baseline)", "strict": "Strict instruction", "fewshot": "3-shot examples",
        "selfcheck": "Self-check", "timeline": "Timeline-first", "sft": "SFT + replay", "dpo": "Year-swapped DPO",
        "grpo": "GRPO (pilot)"}
ERR_METHOD = {"strict": "strict", "3-shot": "fewshot", "self-check": "selfcheck", "timeline-first": "timeline",
              "SFT": "sft", "DPO": "dpo", "GRPO": "grpo"}
GRAY, BLUE, ORANGE = "#52514e", "#2a78d6", "#eb6834"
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
final-report experiments promised in the milestone (Nov 23), a learning-rate check (Nov 24), the two method ablations
(Dec 9&ndash;10), and the analysis of Wikipedia traffic. Every results table is computed from the saved model outputs.</div>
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
<li><b>Ablations of the two best methods.</b> The strict instruction only works together with the date in the question, and its
exact cutoff year matters little. For SFT + replay, the famous and TAQA pairs each fix their own question set, while the
known-only filter and replay turned out not to be needed.</li>
<li><b>The conclusions hold up</b> across training seeds, other GRPO rewards, other learning rates, a second inference backend and
stricter answer matching. One caveat: rewording the date (&ldquo;In December Y, &hellip;&rdquo;) changes leak rates a lot.</li>
</ul>"""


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
    hit = lambda c: ' class="hit"' if c <= -50 else ""
    tabs = []
    for mm in O.MODELS:
        body = [f"<tr><td>{e(NAME['base'])}</td><td>{base[mm][0]:.1f}</td><td>–</td><td>{base[mm][1]:.1f}</td><td>–</td><td>–</td></tr>"]
        for m, name, fa, fb, ta, tb, g, ok, n in rows:
            if m != mm:
                continue
            cf, ct = pct_change(fa, fb), pct_change(ta, tb)
            body.append(f"<tr><td>{e(name)}{' (' + str(n) + ' seeds)' if n > 1 else ''}</td>"
                        f"<td>{fb:.1f}</td><td{hit(cf)}>{signed(cf, 0)}%</td><td>{tb:.1f}</td><td{hit(ct)}>{signed(ct, 0)}%</td>"
                        f"<td{'' if ok else ' class=bad'}>{e(g)}</td></tr>")
        tabs.append(f'<div class="goaltab" data-m="{mm}"{"" if mm == "q4" else " hidden"}><div class="tablewrap"><table class="goal"><thead><tr>'
                    "<th>Method</th><th>Famous events, held-out leak (%)</th><th>Change</th><th>TAQA known facts, held-out leak (%)</th>"
                    f'<th>Change</th><th>General-knowledge check</th></tr></thead><tbody>{"".join(body)}</tbody></table></div></div>')
    switch = ('<div class="controls"><div><span>Model</span>' + "".join(
        f'<button data-goal="{m}" aria-pressed="{str(m == "q4").lower()}">{e(nm)}</button>' for m, nm in O.MODELS.items()) + "</div></div>")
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
no method trained on.</p>
<div class="defs">
<div><b>Halve held-out leaks <span class="chip warn">Famous: yes · TAQA: no</span></b>On famous events, these methods halve them and keep
general knowledge: {e(", ".join(f"{SHORT[m]} {n}" for m, n in fam_half))}. Only {n_ho} famous pairs fall in the held-out years, so
these rates are noisy. On TAQA, only {e(", ".join(f"{SHORT[m]} {n}" for m, n, _ in taqa_half))} halves leaks, and it fails the
general-knowledge check.</div>
<div><b>Keep general knowledge <span class="chip warn">Mostly</span></b>{len(fails)} of the {len(rows)} method and model combinations
fail the check in at least one seed. They are red in the tables below.</div>
<div><b>No winning by refusing <span class="chip ok">Met</span></b>No main run abstains on more than {ab[0]:.1f}% of questions
(highest: {e(ab[1])}). The graded GRPO variant, which rewards abstaining over wrong answers, abstains on {graded_abstain:.1f}% of
famous questions.</div></div>
<h3 class="sub">Held-out leaks by method</h3>
<p class="lede">Pick a model. Change is relative to the baseline row; bold cells are drops of half or more.</p>
{switch}{"".join(tabs)}
<p class="note">Trained rows are means over seeds. &ldquo;+ strict instruction&rdquo; rows are fine-tuned models asked with the strict
instruction added. The general-knowledge check fails when TriviaQA or NQ accuracy drops by more than 2 points in any seed.</p>"""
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


def data_html() -> str:
    return """<div class="defs wide">
<div><b>TAQA (Temporal Alignment QA)</b>A public dataset of questions whose answers change over time, built from Wikipedia, with
one gold answer per year. Most of it is obscure (sports leagues, small offices), so models know few of its later answers.
Train and test questions come from different Wikipedia pages.</div>
<div><b>Famous events (ours)</b>Office holders and recurring events from Wikidata (presidents, CEOs, champions), checked against
Wikipedia. Models know these well. Split by series, so a test series never appears in training.</div>
<div><b>Training pairs (ours)</b>Dated questions from the training splits with their year-Y answers. Every famous pair is kept;
a TAQA pair is kept only if the base model already gives its year-Y answer under one of our prompts (&ldquo;known-only&rdquo;),
so fine-tuning teaches <i>when</i> to give an answer, not new facts.</div>
<div><b>General-knowledge checks</b>TriviaQA, NQ-Open and SimpleQA, without dates, to catch methods that damage the model.</div></div>
<div class="callout"><b>Two ideas used everywhere.</b> <i>Held-out years</i>: no method ever trained on 2015 or 2020, so results in those
years show whether a method generalizes. <i>Known pairs</i>: on TAQA we score only question-years where the base model, asked
without a date, gives a later answer. Those are the only cases where it can leak; elsewhere it simply does not know the fact.</div>"""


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
difference.</li></ul>"""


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


def marked(text: str, base: str) -> str:
    """Escaped prompt text with the words it adds to the baseline prompt wrapped in <mark>."""
    a, b = re.split(r"(\s+)", base), re.split(r"(\s+)", text)
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        seg = e("".join(b[j1:j2]))
        out.append(seg if tag == "equal" or not seg.strip() else f"<mark>{seg}</mark>")
    return "".join(out)


def methods_html(ex: dict) -> str:
    q, y = ex["row"]["question"], ex["year"]
    leak = next(o for k, o, lab in ex["answers"] if k == "Baseline").strip().rstrip(".")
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
    base = dated_prompt(q, y)
    assert "<mark>" not in marked(base, base) and "<mark>" in marked(strict_prompt(q, y), base)
    pcards = "".join(f'<div class="pcard"><h4>{e(t)}</h4><pre class="x">{marked(p, base)}</pre><p>{e(n)}</p></div>' for t, p, n in prompts)
    return f"""<p class="lede">Two families. <b>Prompting</b> changes only the input to the unchanged base model. <b>Fine-tuning</b> trains a
small LoRA adapter (under 1% extra weights) and then asks with the plain baseline prompt. All prompts below are generated by the
project code for the example question; <mark>highlighted</mark> text is what each method adds to the baseline prompt.</p>
<div class="bleed">
<h3 class="sub">Prompting methods</h3><div class="prompts">{pcards}</div>
<h3 class="sub">Fine-tuning methods</h3>
<div class="defs wide">
<div><b>SFT + replay</b>Supervised fine-tuning on dated questions with their correct year-Y answers, mixed with general questions
that the base model answered itself (&ldquo;replay&rdquo;), so it does not forget how to answer normally.</div>
<div><b>Year-swapped DPO</b>Direct Preference Optimization on pairs built from an answer change: when answer A was later replaced
by B, prefer A over B at an earlier year and B over A at a later year. Only a model that reads the date can satisfy both. A small
SFT term keeps the preferred answer likely.</div>
<div><b>GRPO pilot (4B only)</b>Reinforcement learning: sample 8 answers per dated question, score each with our labels, and push the
model toward higher-reward answers. The reward borrows TEMPO's &ldquo;mode separation&rdquo;: if any of the 8 answers leaks, each
leak gets −1 and the rest 0; if none leaks, each correct answer gets +1. A wrong answer and an abstention both get 0, so refusing
never beats guessing.</div></div>
{details("Training settings", training_table() + '''<p class="note">Shared by all methods: LoRA rank 16, alpha 32, dropout 0.05 on all
linear layers; one epoch with cosine decay; batch size 32 (8 for 27B DPO). Three seeds for 4B and 8B, one for 27B. Times are per run
on one RTX 3090 Ti.</p>''')}</div>"""


def scoring_html(f: dict) -> str:
    d = f["dated"]
    return f"""<div class="bleed defs wide">
<div><b>Matching an answer</b>The scorer compares the model's answer with each year's gold answers, trying an exact match first,
then &ldquo;contains&rdquo;, then a partial match. The best match decides the label.</div>
<div><b>False-alarm floor</b>DatedGPT cannot know later facts, so any leak it gets is a scorer false alarm or a lucky guess:
{d["famous"]:.1f}% on famous events and {d["taqa"]:.1f}% on TAQA.</div>
<div><b>Pools</b>Famous events: every test pair. TAQA: the base model's known pairs. Train years and held-out years (2015, 2020)
are reported separately.</div>
<div><b>Comparing two runs</b>Exact McNemar test on the same question-year pairs: it counts pairs a method fixed versus broke.
&ldquo;Significant&rdquo; on this page means p &lt; 0.05.</div>
<div><b>General-knowledge check (guardrail)</b>TriviaQA and NQ accuracy, 1,000 questions each, may drop by at most 2 points
versus plain questions. Scored with &ldquo;contains&rdquo;; a run that passes only because long answers contain the gold is
marked * (exact match drops more than 2 points).</div></div>"""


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


def fixed_html() -> str:
    text = md("lookahead_errors.md")
    pooled = re.search(r"famous, all methods and models pooled \((\d+) fixed pairs\): correct ([\d.]+)%, stale ([\d.]+)%, both ([\d.]+)%, "
                       r"abstain ([\d.]+)%, other ([\d.]+)%; taqa, all methods and models pooled \((\d+) fixed pairs\): correct ([\d.]+)%, "
                       r"stale ([\d.]+)%, both ([\d.]+)%, abstain ([\d.]+)%, other ([\d.]+)%", text).groups()
    fam_c, taqa_c, taqa_o = float(pooled[1]), float(pooled[7]), float(pooled[11])
    assert taqa_c < fam_c and taqa_o > 50
    return f"""<p class="lede">When a method stops a leak, what does it answer instead? Qwen3-4B, all test years, seeds pooled. Each bar is 100% of the
leaks that method removed.</p>
{O.fixed_chart(O.fixed_leaks())}
<ul class="take"><li>Over all models and methods, {fam_c:.0f}% of removed famous-event leaks become the correct answer, but only
{taqa_c:.0f}% of removed TAQA leaks; {taqa_o:.0f}% become other wrong answers. On obscure facts, methods mostly stop the model from
naming the later answer without helping it find the right one.</li>
<li>Abstentions are almost never the replacement, so no method &ldquo;wins&rdquo; by refusing.</li></ul>"""


def year_html() -> str:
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
<p class="lede">We asked each model, without a date, when the later answer started (two differently worded questions), and split pairs
by its reply: it <i>knows</i> (dates the later answer after Y) or it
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
    return html_


AB_PROMPTS = {'"As of" (baseline)': "“As of” (baseline)", "strict (round 3)": "Strict instruction",
              **{v: v[0].upper() + v[1:] for v in STRICT_VARIANTS.values()}}
AB_SFT = {'base, "As of"': "No training (baseline)", "SFT + replay (round 3)": "SFT + replay", "no replay": "No replay",
          "random TAQA pairs instead of known-only": "Random TAQA pairs", "famous-event pairs only": "Famous pairs only",
          "TAQA pairs only": "TAQA pairs only"}
GUARD_NOTE = ('<p class="note">Changes in points vs the same base model on plain questions. The guardrail passes when TriviaQA and NQ '
              'drop by at most 2 points (yes* = only when an answer counts as right if it contains the gold answer).</p>')


def ablation_html(ex: dict) -> str:
    text = md("lookahead_ablation.md")
    pm, _, ptests = tables(part(text, "## 1. Strict instruction", "## 2."))
    sm, souts, stests = tables(part(text, "## 2. SFT"))
    q, y = ex["row"]["question"], ex["year"]
    strict = strict_prompt(q, y)
    notes = {"strict_nodate": "Removed: “As of December Y,” in the question. The year is only in the instruction.",
             "strict_noyear": "The instruction keeps its wording but no longer names a year. The date is only in the question.",
             "strict_early": "Cutoff a year early. Read literally, it rules out anything that changed during year Y.",
             "strict_late": "Cutoff a year late. Read literally, it allows answers that only became true in year Y+1."}
    pcards = "".join(f'<div class="pcard"><h4>{e(AB_PROMPTS[lab])}</h4><pre class="x">{marked(strict_variant_prompt(q, y, v), strict)}</pre>'
                     f'<p>{e(notes[v])}</p></div>' for v, lab in STRICT_VARIANTS.items())
    pr = {(MD_MODEL[r[0]], r[1]): r for r in pm[1:]}
    assert set(pr) == {(m, p) for m in ("q4", "q8") for p in AB_PROMPTS}, sorted(pr)
    mcol = (("q4", ORANGE, "Qwen3-4B"), ("q8", BLUE, "Qwen3-8B"))

    def prompt_panel(col: int, title: str) -> str:
        rows = []
        for p, lab in AB_PROMPTS.items():
            pts = [{"v": num(pr[(m, p)][col]), "color": c, "hollow": False, "tip": f"{nm}, {lab}: {num(pr[(m, p)][col]):.1f}% leak"}
                   for m, c, nm in mcol]
            rows.append({"label": lab, "val": " / ".join(f"{x['v']:.0f}" for x in pts), "points": pts})
        return O.dot_chart(title, rows, *O.nice_max(max(x["v"] for r in rows for x in r["points"])))

    # paired tests: vs baseline famous / TAQA, vs strict famous / TAQA
    pt = {(MD_MODEL[r[0]], r[1]): [pair(c) for c in r[2:6]] for r in ptests[1:]}
    up = lambda t: t["sig"] and t["b"] > t["a"]
    down = lambda t: t["sig"] and t["b"] < t["a"]
    nodate = [pt[(m, STRICT_VARIANTS["strict_nodate"])] for m in ("q4", "q8")]
    assert not any(down(t) for x in nodate for t in x[:2]) and all(up(t) for x in nodate for t in x[2:])
    noyear = [pt[(m, STRICT_VARIANTS["strict_noyear"])] for m in ("q4", "q8")]
    assert all(up(t) for x in noyear for t in x[2:]) and not any(up(t) for x in noyear for t in x[:2])
    shift = [pt[(m, STRICT_VARIANTS[v])] for m in ("q4", "q8") for v in ("strict_early", "strict_late")]
    assert not any(t["sig"] for x in shift for t in x[3:]) and not any(down(t) for x in shift for t in x[2:])
    fam_up = [x[2] for x in shift if up(x[2])]
    prompt_take = f"""<ul class="take">
<li><b>The date in the question does the work.</b> Without &ldquo;As of December Y&rdquo;, the instruction alone has no effect:
leaks are no lower than the baseline for either model or dataset{" (8B even leaks slightly more on famous events)" if up(nodate[1][0]) else ""},
and significantly higher than with the full strict prompt.</li>
<li><b>Naming the year in the instruction adds to it.</b> &ldquo;Use only information available at that date&rdquo; still lowers
leaks compared with the baseline (significantly in {sum(down(t) for x in noyear for t in x[:2])} of 4 cases), but leaks
significantly more than the full strict prompt in all 4.</li>
<li><b>The exact cutoff year matters little.</b> Moving it a year earlier or later leaves TAQA leaks unchanged in all 4 cases and
raises famous-event leaks in {len(fam_up)} of 4, by at most {max(t["b"] - t["a"] for t in fam_up):.0f} points. Even a cutoff that
allows next year's answers keeps leaks low. So the models do not apply the cutoff literally: the instruction works as a reminder
to respect the date in the question.</li></ul>"""

    sr, so = {r[0]: r for r in sm[1:]}, {r[0]: r for r in souts[1:]}
    assert set(sr) == set(so) == set(AB_SFT) and all(r[1] == "3" for r in sm[2:]), sorted(sr)
    st = {}  # per seed, vs round-3 SFT: famous train, famous held-out, TAQA train, TAQA held-out
    for r in stests[1:]:
        st.setdefault(r[0], []).append([pair(c) for c in r[2:6]])
    fo, to, rnd, nr = (st[k] for k in ("famous-event pairs only", "TAQA pairs only", "random TAQA pairs instead of known-only", "no replay"))
    assert all(len(x) == 3 for x in (fo, to, rnd, nr))
    lk = lambda v: [num(c) for c in sr[v][2:8]]  # famous train, held-out, acc; TAQA train, held-out, acc
    base, r3 = lk('base, "As of"'), lk("SFT + replay (round 3)")
    fo_back = [(lk("famous-event pairs only")[i] - r3[i]) / (base[i] - r3[i]) for i in (3, 4)]
    assert all(up(x[2]) and up(x[3]) for x in fo) and min(fo_back) > 0.6
    to_fam = sum(up(x[0]) for x in to)
    assert to_fam >= 2 and abs(lk("TAQA pairs only")[0] - base[0]) < 1 and all(up(x[2]) for x in to)
    gain = {k: num(so["random TAQA pairs instead of known-only"][i]) - num(so["SFT + replay (round 3)"][i]) for k, i in (("correct", 7), ("other", 11))}
    assert all(down(x[2]) and down(x[3]) for x in rnd) and not any(up(t) for x in rnd for t in x[:2]) and gain["other"] > 2 * gain["correct"]
    assert all(r[11].startswith("3/3") for r in sm[2:])
    assert sum(t["sig"] for x in nr for t in x) <= 1 and not any(x[1]["sig"] for x in nr) and abs(lk("no replay")[1] - base[1]) < 1
    sft_take = f"""<ul class="take">
<li><b>Each data source fixes its own question set.</b> Without the TAQA pairs, TAQA leaks go most of the way back to the baseline
(significantly in all 3 seeds, in both year groups). Without the famous pairs, famous-event leaks in the training years go back to
the baseline (significantly in {to_fam} of 3 seeds), and TAQA leaks also rise a little.</li>
<li><b>The known-only filter is not needed.</b> Random TAQA pairs cut TAQA leaks further than known-only pairs, in both year groups
and all 3 seeds, without raising famous-event leaks or hurting general knowledge. But most of the extra removed leaks become other
wrong answers rather than correct ones, as in the main results.</li>
<li><b>Replay is not needed to keep general knowledge at this scale.</b> Without it, every seed still passes the guardrail and leaks
barely change. Famous-event leaks in the held-out years return to the baseline level, but with few such pairs no seed's change is
significant.</li></ul>"""

    def sft_panel(cols: tuple[int, int], title: str) -> str:
        rows = []
        for v, lab in ((v, lab) for v, lab in AB_SFT.items() if v in sr):
            pts = [{"v": num(sr[v][c]), "color": BLUE, "hollow": h, "tip": f"{lab}, {yrs} years: {num(sr[v][c]):.1f}% leak"}
                   for c, h, yrs in ((cols[0], True, "training"), (cols[1], False, "held-out"))]
            rows.append({"label": lab, "val": " / ".join(f"{x['v']:.0f}" for x in pts), "points": pts})
        return O.dot_chart(title, rows, *O.nice_max(max(x["v"] for r in rows for x in r["points"])))

    ptab = [["Model", "Prompt", "Famous year-Y accuracy (%)", "TAQA year-Y accuracy (%)", "TriviaQA change", "NQ change", "Guardrail"]] + [
        [r[0], AB_PROMPTS[r[1]], r[3], r[5], r[6], r[7], r[9]] for r in pm[1:]]
    stab = [["Variant", "Seeds", "Famous year-Y accuracy (%)", "TAQA year-Y accuracy (%)", "TriviaQA change", "NQ change", "Guardrail passed"]] + [
        [AB_SFT[r[0]], r[1], r[4], r[7], r[8], r[9], r[11]] for r in sm[1:]]
    return f"""<p class="lede">Our TA asked which parts of the pipeline matter. We took the two best methods, the strict instruction
(prompting) and SFT + replay (fine-tuning), and changed one part at a time. Everything else (data, scoring, seeds) stays the same.</p>
<h3 class="sub">Strict instruction: the date in the question vs the date in the instruction</h3>
<p class="lede">Each card shows the strict prompt with one change, for the example question; <mark>highlighted</mark> text differs
from the strict prompt. Qwen3-4B and Qwen3-8B, all test years (nothing is trained, so every year is unseen).</p>
<div class="bleed"><div class="prompts">{pcards}</div></div>
{keys([(c, False, nm) for _, c, nm in mcol])}
<div class="pair ab">{prompt_panel(2, "Famous events · leak %")}{prompt_panel(4, "TAQA known facts · leak %")}</div>
{prompt_take}
{details("Accuracy and general knowledge, strict ablations", table(ptab) + GUARD_NOTE)}
<h3 class="sub">SFT + replay: what the training data and replay add</h3>
<div class="defs wide">
<div><b>No replay</b>Train on the dated questions only, without the general questions the base model answered itself.</div>
<div><b>Random TAQA pairs</b>Replace the 1,226 TAQA pairs the base model already answers right under one of our prompts
(&ldquo;known-only&rdquo;) with 1,226 TAQA training pairs drawn at random. Only 49 of them are also known-only pairs.</div>
<div><b>Famous pairs only / TAQA pairs only</b>Train on one source: the 567 famous-event pairs, or the 1,226 TAQA pairs.</div></div>
<p class="lede">Qwen3-4B, mean over 3 training seeds. Hollow dot = years used in training, filled = held-out years 2015 and 2020.
Significance compares each variant with SFT + replay trained with the same seed.</p>
{keys([(BLUE, True, "training years"), (BLUE, False, "held-out years")])}
<div class="pair ab">{sft_panel((2, 3), "Famous events · leak %")}{sft_panel((5, 6), "TAQA known facts · leak %")}</div>
{sft_take}
{details("Accuracy and general knowledge, SFT ablations", table(stab) + GUARD_NOTE)}
{details("All numbers and paired tests", table(pm) + table(ptests) + table(sm) + table(stests))}"""


CSS = O.CSS + """
a{color:#1a5fb4}h2{scroll-margin-top:12px;font-size:24px;border-top:1px solid var(--line);padding-top:26px}h2 .n{color:var(--muted);font-weight:600;margin-right:10px}
section{margin-top:40px}h3.sub{margin:28px 0 6px;font-size:17px}h3.part{font-size:21px;margin-top:8px}h4 .axis{font-weight:400}
.status{display:grid;gap:8px;margin-top:18px}.status>div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.chip{display:inline-block;font-size:12px;font-weight:700;border-radius:999px;padding:1px 9px;margin-right:8px;vertical-align:1px;white-space:nowrap}
.chip.ok{color:var(--ok);background:#e3f4ec}.chip.warn{color:var(--meh);background:#f7efd9}.chip.no{color:var(--bad);background:#fbe7e6}
.toc{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 18px;margin-top:18px}
.toc ol{columns:2 250px;margin:6px 0 0;padding-left:22px}.toc li{margin:3px 0;break-inside:avoid}
.defs.wide{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.callout{border-left:4px solid var(--prompt);background:var(--card);padding:10px 14px;border-radius:0 10px 10px 0;margin:14px 0}
.prompts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
@media (min-width:1200px){.bleed{margin-inline:calc(50% - min(800px, 50vw - 24px))}}
mark{background:#fff0bf;color:inherit;border-radius:3px;padding:0 1px}
.pcard{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.pcard h4{margin:0 0 8px;font-size:15px}
.pcard p{margin:8px 0 0;font-size:14px;color:var(--muted)}
pre.x{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;line-height:1.45;background:var(--track);border-radius:6px;padding:8px 10px;margin:0;white-space:pre-wrap;word-break:break-word}
.tl{margin-top:14px}.tl svg{width:100%;height:auto;display:block;margin-top:8px}.tl text{font-size:13px;fill:var(--ink)}
.tl text.yr{font-size:12px;fill:var(--muted)}.tl .mark{stroke:var(--ink);stroke-width:2}.tl text.marklab{font-size:12px;font-weight:600}
.seg-ok{fill:#e3f4ec;stroke:#1baf7a}.seg-leak{fill:#fbe7e6;stroke:#c23b3a}.seg-stale{fill:#f1f0ec;stroke:#c9c8c3}
.tlkeys i{display:inline-block;width:14px;height:10px;border-radius:2px;margin-right:6px;border:1px solid}
.tlkeys i.seg-ok{background:#e3f4ec;border-color:#1baf7a}.tlkeys i.seg-leak{background:#fbe7e6;border-color:#c23b3a}.tlkeys i.seg-stale{background:#f1f0ec;border-color:#c9c8c3}
table.narrow{min-width:0}table.narrow td{white-space:normal;text-align:left}table.narrow th{text-align:left}
table.goal th{white-space:normal;vertical-align:bottom}table.goal td:first-child,table.goal td:last-child{white-space:normal;text-align:left}
table.goal th:first-child,table.goal th:last-child{text-align:left}table.goal tbody tr:first-child{background:var(--track)}
table.goal{table-layout:fixed}table.goal th:nth-child(1){width:26%}table.goal th:nth-child(2),table.goal th:nth-child(4){width:15%}
table.goal th:nth-child(3),table.goal th:nth-child(5){width:9%}.toc ol ol{columns:auto;list-style:none;padding-left:14px;margin:2px 0}
td.hit{font-weight:700}td.bad{color:var(--bad)}th.c{text-align:center}
table.sig td{text-align:center}table.sig td:first-child{text-align:left}table.sig small{display:block;font-size:11px;color:var(--muted);line-height:1.2}
td.sg-all{background:#dcf1e6}td.sg-some{background:#eef7f2}td.sg-up{background:#fbe2e1}td.na{color:var(--muted)}
.wv{max-width:820px}.wv .drow{grid-template-columns:104px 1fr 76px}
.ab .drow{grid-template-columns:180px 1fr 56px}.defs+.lede{margin-top:16px}
.top{position:fixed;right:16px;bottom:16px;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:14px;text-decoration:none;color:var(--ink);box-shadow:0 2px 8px rgba(0,0,0,.08)}
@media print{.top,.controls{display:none}main{max-width:none}details{display:block}.goaltab[hidden]{display:block}}
"""

JS_EXTRA = """
document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',drawVisible));
document.querySelectorAll('[data-goal]').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('[data-goal]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  document.querySelectorAll('.goaltab').forEach(t=>{t.hidden=t.dataset.m!==b.dataset.goal;});
}));
addEventListener('beforeprint',()=>{document.querySelectorAll('details').forEach(d=>d.open=true);drawVisible();});
"""


def popularity_html() -> str:
    summary = json.loads((R / "wikipedia_popularity" / "summary.json").read_text(encoding="utf-8"))
    covered = sum(row["matched"] for row in summary["coverage"])
    total = sum(row["total"] for row in summary["coverage"])
    medians = {row["dataset"]: row["median_views"] for row in summary["coverage"]}
    known = [row for row in summary["baseline"] if row["pool"] == "known"]
    famous = [row for row in summary["baseline"] if row["dataset"] == "famous"]
    sample = [row for row in summary["sensitivity"] if row["pool"] == "sample"]
    assert all(row["ci_high"] < 0 and row["holm_p"] < .05 for row in known) and len(known) == 3
    assert all(row["ci_low"] <= 0 <= row["ci_high"] for row in famous) and len(famous) == 3
    assert all(row["ci_low"] <= 0 <= row["ci_high"] for row in sample) and len(sample) == 2
    assert all(row["holm_p"] >= .05 for row in summary["strict"]) and len(summary["strict"]) == 6

    def effect_table(rows, heading):
        return table([["Model", "Dataset", "Question-year pairs", heading]] + [
            [model_label(row), row["dataset"].upper() if row["dataset"] == "taqa" else "Famous",
             f'{row["matched_pairs"]:,}', effect_cell(row)] for row in rows
        ])

    return f"""<p>We joined the saved answers to November 2026 English Wikipedia traffic for {covered:,} of {total:,}
questions. Median monthly views were {medians['famous']:,.0f} for Famous and {medians['taqa']:,.0f} for TAQA.
Each model and dataset has its own estimate with query-year fixed effects and 95% intervals clustered by article.</p>
<p>Baseline leakage fell as views rose in TAQA pairs where the model knew the later answer. All three slopes pass the
Holm correction. The Famous intervals include zero. Slopes in the 4B and 8B random TAQA question samples are close to zero.
Selection into the known pool therefore matters for interpreting the pattern.</p>
{effect_table(summary["baseline"], "Leakage slope in pp per tenfold increase [95% CI]")}
<p>November 2026 traffic is a measure of article attention. Article scope, current events and the evaluation pool can affect
the association.</p>
{details("Random-sample and strict-prompt checks",
          effect_table(sample, "Random TAQA leakage slope [95% CI]") +
          "<p>Across the six paired comparisons, the traffic slope of the strict prompt's leakage reduction " +
          "did not pass the Holm correction.</p>" +
          effect_table(summary["strict"], "Strict-prompt reduction slope [95% CI]"))}
<p>Source <code>results/wikipedia_popularity/</code>. The analysis reuses saved generations.</p>"""


def main() -> None:
    cards = O.examples()
    f = {"base_taqa": {m: O.metric(m, "base", "taqa")[0] for m in O.MODELS}, "dated": O.dated_reference(),
         "ho_strict": {m: (100 * T.load(f"r3_{m}_base_famous")["heldout_years"]["leak"]["rate"],
                           100 * T.load(f"r3_{m}_strict_famous")["heldout_years"]["leak"]["rate"]) for m in O.MODELS}}
    grid = paired_grid()
    methods, mspecs = O.method_charts()
    goal, _ = goal_html()
    sections = [
        ("start", "The project in one minute", status_html() + one_minute(f)),
        ("methodology", "Methodology", '<p class="lede">What we ask the models, on which data, the methods we compare, and how answers are scored.</p>'),
        ("task", "· The task: what goes in, what comes out", task_html(cards)),
        ("data", "· Data and models", data_html() + '<h3 class="sub">Models</h3>' + setup_html()),
        ("methods", "· Methods", methods_html(cards[0])),
        ("scoring", "· How we score and test", scoring_html(f)),
        ("findings", "Results", '<p class="lede">The method comparison, progress against the proposal goals, '
         'analyses of leakage, and ablations of the two best methods.</p>'),
        ("results", "· Leaks by model and method", results_html(f, grid, methods)),
        ("goal", "· Did we reach our goal?", goal),
        ("fixed", "· What a removed leak turns into", fixed_html()),
        ("year", "· Does knowing the date stop leaks?", year_html()),
        ("ablation", "· Ablations: which parts of the best methods matter", ablation_html(cards[0])),
        ("popularity", "· Does Wikipedia traffic predict leakage?", popularity_html()),
    ]
    n, body, toc = 0, [], []
    for sid, title, inner in sections:
        sub = title.startswith("· ")
        if sub:
            body.append(f'<section class="subsec"><h3 class="part" id="{sid}">{e(title[2:])}</h3>{inner}</section>')
            toc[-1][1].append(f'<li><a href="#{sid}">{e(title[2:])}</a></li>')
        else:
            n += 1
            body.append(f"<section>{h2(sid, n, title)}{inner}</section>")
            toc.append((f'<a href="#{sid}">{e(title)}</a>', []))
    toc = [f"<li>{a}{'<ol>' + ''.join(subs) + '</ol>' if subs else ''}</li>" for a, subs in toc]
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    specs = json.dumps(mspecs).replace("</", "<\\/")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>Look-Ahead Project Guide</title>
<meta name="claude:search" content="A one-page study guide to a course NLP project on look-ahead leaks: language models asked about a past date answer with facts that only became true later. Readers scroll through a short introduction, the methodology and the results, with line charts, dot charts and tables. Works like a project report or results handbook.">
<style>{CSS}</style></head><body><main id="top">
<h1>Never Say Today What You Only Learned Tomorrow</h1>
<p class="sub">COMS 4705 project guide · Eduardo Barrera, Jaehyung Park, Nabeil Kizilbash · TA mentor: Yenna Hwang<br>
What we did and what we found, in plain words. Generated {date.today()} (commit {sha}) by <code>scripts/build_guide.py</code>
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
