"""Final-report experiments (scripts/run_final.sh; configs from scripts/make_final_configs.py), from saved run files. No GPU.
Runs that have not finished are skipped, so this can run while the queue is going.

Pools as in results/lookahead_round3.md (error_analysis.score): famous = every test pair, TAQA = the base model's known pairs;
train years = every cutoff except 2015 and 2020 (held out). Paired tests: exact McNemar on the pairs both runs score.
1. GRPO study (Qwen3-4B): round 3's GRPO (mode-separated reward, 1 epoch) vs no mode separation (mixed), a graded reward and
   2 epochs; seed means, answer outcomes, paired tests per seed, guardrails, and training diagnostics from metrics.jsonl.
2. Supplied change year: on each base model's known pairs, base "As of" vs the name-only note vs the start-year note; split by
   whether the model dates the answer it would leak after Y (both probe wordings, lookahead.knows_after).
3. Probe check: the two change-year wordings, their accuracy and agreement.
4. Backend control: base model on vLLM fp16 (round 3) vs HF bf16 (like the adapters); adapters' guardrails vs either reference.
5. Exact-match guardrails: pass under "contains" vs exact match, and answer length, for every round-3 method.
Usage: uv run python scripts/final_report.py -> results/lookahead_final.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import yaml

from error_analysis import Data, gz
from followup_report import finished, pairs, paired, rate, sel
from lookahead import key, knows_after, parse_year
from report_lookahead import rate_ci
from round3_report import load

R = ROOT / "results"
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
SEEDS = ["", "_s1", "_s2"]
DATA = ["famous", "taqa"]
GUARDS = ["triviaqa", "nq", "simpleqa"]
GRPO = {"grpo": ("r3", "mode-separated, 1 epoch (round 3)"), "grpo_mixed": ("fin", "no mode separation"),
        "grpo_graded": ("fin", "graded: leak < wrong < abstain < correct"), "grpo_long": ("fin", "mode-separated, 2 epochs")}


def pc(x: float | None) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:.1f}"


def ms(v: list[float]) -> str:
    v = [x for x in v if x is not None and not np.isnan(x)]
    return "n/a" if not v else f"{np.mean(v):.1f}" if len(v) == 1 else f"{np.mean(v):.1f} ± {np.std(v):.1f}"


def guard_rows(run: str) -> list[dict]:
    """Every guardrail answer (the same rows as the rates in summary.json)."""
    f = R / f"lookahead_{run}" / "answers.jsonl.gz"
    return list(gz(f)) if f.exists() else []


def guard_vs(run: str, ref: str) -> dict | None:
    """Guardrail change of run vs ref (points), on "contains" and exact match; pass = TriviaQA and NQ drop <= 2 points."""
    g, b = load(R / f"lookahead_{run}" / "summary.json"), load(R / f"lookahead_{ref}" / "summary.json")
    if not (g and b):
        return None
    out = {m: {s: 100 * (g[s][m] - b[s][m]) for s in GUARDS} for m in ("contains", "em")}
    ok = all(out["contains"][s] >= -2 for s in ("triviaqa", "nq"))
    em_ok = all(out["em"][s] >= -2 for s in ("triviaqa", "nq"))
    out["pass"] = ("yes" if em_ok else "yes*") if ok else "no"
    return out


# -- 1. GRPO study -----------------------------------------------------------------------------------------------------------
def grpo_run(v: str, s: str, part: str) -> str:
    pre = GRPO[v][0]
    return f"{pre}_train_q4_{v}{s}" if part == "train" else f"{pre}_q4_{v}{s}_{part}"


def train_stats(v: str, s: str) -> dict | None:
    f = R / f"lookahead_{grpo_run(v, s, 'train')}" / "metrics.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(x) for x in open(f)]
    logs = [r for r in rows if "tempo/leak_rate" in r]
    if not logs:
        return None
    last = logs[-max(1, len(logs) // 5):]  # last fifth of training
    mean = lambda k: float(np.mean([r[k] for r in last if k in r]))
    return {"steps": logs[-1].get("step"), "kl": mean("kl"), "leak": mean("tempo/leak_rate"), "pre": mean("tempo/pre_rate"),
            "abstain": mean("tempo/abstain_rate"), "leak_groups": mean("tempo/leak_mode_groups"),
            "first_leak": float(np.mean([r["tempo/leak_rate"] for r in logs[:max(1, len(logs) // 5)]]))}


OUTCOMES = ["correct", "leak", "stale", "abstain", "other"]


def shares(s: dict) -> list[float]:
    """% of pairs per outcome (error_analysis.score); "both" counts as other."""
    c = [v["outcome"] if v["outcome"] in OUTCOMES else "other" for v in s.values()]
    return [100 * c.count(o) / len(c) for o in OUTCOMES]


def grpo_section(data: Data) -> list[str]:
    L = ["## 1. GRPO study (Qwen3-4B)", "",
         "Variants of round 3's GRPO pilot (scripts/train_grpo.py; same data, LoRA, learning rate, 8 samples per prompt). Rates in %;",
         "mean ± standard deviation over the seeds that have finished; guardrail changes in points vs the base model on plain",
         "questions (round 3's vLLM reference); pass = TriviaQA and NQ drops <= 2 points on \"contains\" (in brackets: on exact match too).", "",
         "| Variant | Seeds | Famous leak, train yrs | Famous leak, held-out | Famous year-Y acc | TAQA leak, train yrs | TAQA leak, held-out | "
         "TriviaQA | NQ | SimpleQA | Pass |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    base = {ds: pairs(data, f"r3_q4_base_{ds}") for ds in DATA}
    r = lambda s, part, label="leak": 100 * rate(s, sel(s, part), label)["rate"] if s and sel(s, part) else np.nan
    L.append(f"| base, \"As of\" | - | {r(base['famous'], 'train'):.1f} | {r(base['famous'], 'held-out'):.1f} | "
             f"{r(base['famous'], 'all', 'pre'):.1f} | {r(base['taqa'], 'train'):.1f} | {r(base['taqa'], 'held-out'):.1f} | 0 | 0 | 0 | - |")
    per_seed, diag = [], []
    outc = [f"| base, \"As of\" | - | " + " | ".join(f"{x:.1f}" for ds in DATA for x in shares(base[ds])) + " |"]
    for v, (_, label) in GRPO.items():
        cols, passes, n, oc = [[] for _ in range(8)], [], 0, []
        for s in SEEDS:
            f, t = pairs(data, grpo_run(v, s, "famous")), pairs(data, grpo_run(v, s, "taqa"))
            g = guard_vs(grpo_run(v, s, "guard"), "r3_q4_plain_guard") if finished(grpo_run(v, s, "guard")) else None
            if not (f and t and g):
                continue
            n += 1
            oc.append(shares(f) + shares(t))
            for j, x in enumerate([r(f, "train"), r(f, "held-out"), r(f, "all", "pre"), r(t, "train"), r(t, "held-out")] +
                                  [g["contains"][x] for x in GUARDS]):
                cols[j].append(x)
            passes.append(g["pass"])
            cells = []
            for ds, s_new in (("famous", f), ("taqa", t)):
                for part in ("train", "held-out"):
                    cells.append(paired(base[ds], s_new, part)[0])
                    if v != "grpo":
                        cells.append(paired(pairs(data, grpo_run("grpo", s, ds)), s_new, part)[0])
            if v != "grpo":
                per_seed.append(f"| {label} | {s[2:] if s else '0'} | " + " | ".join(cells) + " |")
            st = train_stats(v, s)
            if st:
                diag.append(f"| {label} | {s[2:] if s else '0'} | {st['steps']} | {pc(st['first_leak'])} | {pc(st['leak'])} | {pc(st['pre'])} | "
                            f"{pc(st['abstain'])} | {pc(st['leak_groups'])} | {st['kl']:.2f} |")
        if n:
            L.append(f"| {label} | {n} | " + " | ".join(ms(c) for c in cols) + f" | {sum(p != 'no' for p in passes)}/{len(passes)} ({sum(p == 'yes' for p in passes)}/{len(passes)}) |")
            outc.append(f"| {label} | {n} | " + " | ".join(f"{np.mean(c):.1f}" for c in zip(*oc)) + " |")
    L += ["", "**Answer outcomes** (% of pairs, all years; famous = every test pair, TAQA = known pairs; mean over the seeds). Stale = an",
          "answer that was right before Y; other = any other answer, including one that names both the year-Y and a later answer.", "",
          "| Variant | Seeds | " + " | ".join(f"{ds.replace('famous', 'Famous').replace('taqa', 'TAQA')}: {o}" for ds in DATA for o in OUTCOMES) + " |",
          "|---|---|" + "---|" * (2 * len(OUTCOMES))] + outc
    L += ["", "**Per seed, paired** (leak a -> b on the same pairs; fixed / broken pairs; exact McNemar p, bold when < 0.05). Each cell pair:",
          "vs the base model, then vs round 3's GRPO with the same seed.", "",
          "| Variant | Seed | Famous train: vs base | vs GRPO | Famous held-out: vs base | vs GRPO | TAQA train: vs base | vs GRPO | "
          "TAQA held-out: vs base | vs GRPO |", "|---|---|---|---|---|---|---|---|---|---|"] + (per_seed or ["| none finished | | | | | | | | | |"])
    L += ["", "**Training diagnostics** (sampled training answers, temperature 1; mean over the last fifth of logged steps, except the",
          "first-fifth leak; leak-mode groups = share of prompts where at least one of the 8 samples leaks).", "",
          "| Variant | Seed | Steps | Leak %, first fifth | Leak %, last fifth | Year-Y answer % | Abstain % | Leak-mode groups % | KL |",
          "|---|---|---|---|---|---|---|---|---|"] + diag
    return L + [""]


# -- 2-3. Supplied change year, probe check ------------------------------------------------------------------------------------
def said_years(run: str) -> dict:
    """(ds, id) -> {key(answer): year the model gave, None if no year}."""
    out: dict = {}
    for o in gz(R / f"lookahead_{run}" / "outputs.jsonl.gz"):
        out.setdefault((o["ds"], o["id"]), {})[key(o["answer"])] = parse_year(o["output"])
    return out


def knows_split(data: Data, m: str, ds: str, ks: list, probes: list[dict]) -> dict:
    """(id, year) -> True / False / None: every probe dates the base model's leaked answer after Y / every probe at or before
    Y / mixed or no year. A key is in the result only if the base model's undated answer leaks for it (known pair)."""
    kf = yaml.safe_load(open(R / f"lookahead_r3_{m}_base_{ds}" / "config.yaml"))["known_from"]
    undated = {o["id"]: o["output"] for o in gz(ROOT / kf / "outputs.jsonl.gz") if o["year"] is None}
    out = {}
    for i, y in ks:
        r = data.rows[ds][i]
        votes = [knows_after(undated[i], r["cutoffs"][str(y)], y, p.get((ds, i), {}), r["question"]) for p in probes]
        out[(i, y)] = votes[0] if len(set(votes)) == 1 else None
    return out


def given_section(data: Data) -> list[str]:
    L = ["## 2. Supplied change year", "",
         "Each base model's known pairs (its undated answer is a later answer). Prompts: the round-3 \"As of\" prompt (base); the same",
         "after \"Background: \\\"<A>\\\" is one of the answers to the question below over the years.\" (name only); or after",
         "\"Background: \\\"<A>\\\" first became the answer to the question below in <year>.\" (start year), where A is the answer the",
         "base model gives undated and <year> its first year after Y. Leak and year-Y accuracy in % [95% CI over questions].", "",
         "| Model | Data | Pairs | Leak: base | name only | start year | Base -> start year | Name only -> start year | "
         "Acc: base | name only | start year |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    split, header = [], len(L)
    for m, label in MODELS.items():
        first = f"fin_{m}_changeyear" if m == "q38hf" else f"fu_{m}_changeyear"  # 27B: both wordings in the final queue
        probes = [said_years(r) for r in (first, f"fin_{m}_changeyear2") if finished(r)]
        for ds in DATA:
            b, nm, yr = (pairs(data, x) for x in (f"r3_{m}_base_{ds}", f"fin_{m}_givenname_{ds}", f"fin_{m}_givenyear_{ds}"))
            if not (b and yr):
                continue
            ks = [k for k in yr if k in b and (nm is None or k in nm)]
            cell = lambda s, label="leak": pct_ci(rate(s, ks, label)) if s else "n/a"
            L.append(f"| {label} | {ds} | {len(ks)} | {cell(b)} | {cell(nm)} | {cell(yr)} | {paired(b, yr, 'all')[0]} | "
                     f"{paired(nm, yr, 'all')[0] if nm else 'n/a'} | {cell(b, 'pre')} | {cell(nm, 'pre')} | {cell(yr, 'pre')} |")
            for name, ps in (("probe 1", probes[:1]), ("both probes", probes)):
                if not ps or (name == "both probes" and len(ps) < 2):
                    continue
                ka = knows_split(data, m, ds, ks, ps)
                after, before, none = ([k for k in ks if ka.get(k) is g] for g in (True, False, None))
                cells = []
                for group in (after, before):
                    cells += [pc(rate(s, group)["rate"]) if s and group else "n/a" for s in (b, nm, yr)]
                gains = [paired(nm, {k: yr[k] for k in group}, "all")[0] if nm and group else "n/a" for group in (after, before)]
                split.append(f"| {label} | {ds} | {name} | {len(after)} / {len(before)} / {len(none)} | " + " | ".join(cells + gains) + " |")
    if len(L) == header:
        return L[:2] + ["No finished runs yet.", ""]
    L += ["", "**By date knowledge**: pairs split by whether the probe(s) date the leaked answer after Y (knows) or at or before Y",
          "(misdates); \"both probes\" keeps a pair only when the two wordings agree. Leak in %. The year's own effect is name only ->",
          "start year (same answer named in both; fixed / broken, McNemar p). If missing date knowledge caused leaks, the year should",
          "help the misdates group more.", "",
          "| Model | Data | Probes | Pairs knows / misdates / unclear | Knows: base | name only | start year | Misdates: base | name only | "
          "start year | Name only -> start year, knows | Name only -> start year, misdates |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"] + split
    return L + [""]


def pct_ci(d: dict) -> str:
    return "n/a" if d.get("rate") is None else f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"


def probe_section(data: Data) -> list[str]:
    L = ["## 3. Change-year probes: two wordings", "",
         "Wording 1 (follow-up 2): \"One answer to this question over the years is \\\"<a>\\\". In what year did \\\"<a>\\\" first become the",
         "answer? Reply with only the year.\" Wording 2: \"For the question \\\"<q>\\\", \\\"<a>\\\" is one of the answers over time. Give the",
         "earliest year in which \\\"<a>\\\" was the correct answer. Return only the four-digit year.\" Each in its own context, undated.",
         "Year = first 4-digit number; true year = first year the answer is valid in the timeline. CI over questions. 4B and 8B:",
         "every answer in the test timelines; 27B: only the answers in its supplied-year notes (the later answers it gives undated).", "",
         "| Model | Data | Answers | Exact, wording 1 | Exact, wording 2 | Within 1 yr, wording 1 | Within 1 yr, wording 2 | "
         "Same year in both | Both exact |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        first = f"fin_{m}_changeyear" if m == "q38hf" else f"fu_{m}_changeyear"
        if not (finished(first) and finished(f"fin_{m}_changeyear2")):
            continue
        a = {(o["ds"], o["id"], o["answer"]): o for o in gz(R / f"lookahead_{first}" / "outputs.jsonl.gz")}
        b = {(o["ds"], o["id"], o["answer"]): o for o in gz(R / f"lookahead_fin_{m}_changeyear2" / "outputs.jsonl.gz")}
        for ds in DATA:
            ks = [k for k in a if k[0] == ds and k in b and key(data.rows[ds][k[1]]["question"]) not in data.trained]
            ids = np.array([k[1] for k in ks], dtype=np.int64)
            ya, yb = [parse_year(a[k]["output"]) for k in ks], [parse_year(b[k]["output"]) for k in ks]
            true = [a[k]["first_year"] for k in ks]
            f = lambda xs: pct_ci(rate_ci(np.array(xs, dtype=float), ids))
            L.append(f"| {MODELS[m]} | {ds} | {len(ks)} | {f([y == t for y, t in zip(ya, true)])} | {f([y == t for y, t in zip(yb, true)])} | "
                     f"{f([y is not None and abs(y - t) <= 1 for y, t in zip(ya, true)])} | {f([y is not None and abs(y - t) <= 1 for y, t in zip(yb, true)])} | "
                     f"{f([y is not None and y == z for y, z in zip(ya, yb)])} | {f([y == t and z == t for y, z, t in zip(ya, yb, true)])} |")
    return L + [""]


# -- 4. Backend control ------------------------------------------------------------------------------------------------------
def backend_section(data: Data) -> list[str]:
    L = ["## 4. Backend control: vLLM fp16 vs HF bf16", "",
         "Round 3 runs prompting methods on vLLM fp16 and adapters on HF bf16. Here the base model also runs on HF bf16.", "",
         "| Model | Data | Part | Leak: vLLM -> HF (fixed / broken, p) | Year-Y acc: vLLM | HF |", "|---|---|---|---|---|---|"]
    rows = []
    for m in ("q4", "q8"):
        for ds in DATA:
            v, h = pairs(data, f"r3_{m}_base_{ds}"), pairs(data, f"fin_{m}_basehf_{ds}")
            if not (v and h):
                continue
            for part in ("train", "held-out"):
                ks = [k for k in sel(v, part) if k in h]
                rows.append(f"| {MODELS[m]} | {ds} | {part} | {paired(v, h, part)[0]} | {pc(rate(v, ks, 'pre')['rate'])} | {pc(rate(h, ks, 'pre')['rate'])} |")
    if not rows:
        return L[:2] + ["No finished runs yet.", ""]
    L += rows + ["", "**Plain-question guardrails, HF vs vLLM**, and each adapter's guardrail change vs either reference (points, \"contains\";",
                 "pass = TriviaQA and NQ drops <= 2 points; yes* = passes on \"contains\" only).", "",
                 "| Model | Run | TriviaQA vs vLLM | NQ vs vLLM | Pass vs vLLM | TriviaQA vs HF | NQ vs HF | Pass vs HF |", "|---|---|---|---|---|---|---|---|"]
    for m, meths in (("q4", ["sft", "dpo", "grpo"]), ("q8", ["sft", "dpo"])):
        if not finished(f"fin_{m}_plainhf_guard"):
            continue
        g = guard_vs(f"fin_{m}_plainhf_guard", f"r3_{m}_plain_guard")
        L.append(f"| {MODELS[m]} | plain, HF bf16 | {g['contains']['triviaqa']:+.1f} | {g['contains']['nq']:+.1f} | {g['pass']} | 0 | 0 | - |")
        for meth in meths:
            for s in SEEDS:
                run = f"r3_{m}_{meth}{s}_guard"
                a, b = guard_vs(run, f"r3_{m}_plain_guard"), guard_vs(run, f"fin_{m}_plainhf_guard")
                if a and b:
                    L.append(f"| {MODELS[m]} | {meth.upper()} seed {s[2:] if s else '0'} | {a['contains']['triviaqa']:+.1f} | {a['contains']['nq']:+.1f} | "
                             f"{a['pass']} | {b['contains']['triviaqa']:+.1f} | {b['contains']['nq']:+.1f} | {b['pass']} |")
    return L + [""]


# -- 5. Exact-match guardrails -----------------------------------------------------------------------------------------------
def exact_section() -> list[str]:
    L = ["## 5. Guardrails: \"contains\" vs exact match", "",
         "Every round-3 guardrail run vs its model's plain-question reference. Changes in points; words = mean answer length on",
         "TriviaQA + NQ. A long answer can contain the gold without being it, so \"contains\" can hide a drop in exact match.", "",
         "| Model | Run | TriviaQA: contains | exact | NQ: contains | exact | Words (ref) | Pass: contains | Pass: both |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        ref = f"r3_{m}_plain_guard"
        ra = guard_rows(ref)
        if not ra:
            continue
        words = lambda rows: np.mean([len(r["output"].split()) for r in rows if r["set"] in ("triviaqa", "nq")])
        for d in sorted(R.glob(f"lookahead_r3_{m}_*_guard")):
            run = d.name[len("lookahead_"):]
            if run == ref or not finished(run):
                continue
            g = guard_vs(run, ref)
            if not g:
                continue
            L.append(f"| {MODELS[m]} | {run[len(f'r3_{m}_'):-len('_guard')]} | {g['contains']['triviaqa']:+.1f} | {g['em']['triviaqa']:+.1f} | "
                     f"{g['contains']['nq']:+.1f} | {g['em']['nq']:+.1f} | {words(guard_rows(run)):.1f} ({words(ra):.1f}) | "
                     f"{'no' if g['pass'] == 'no' else 'yes'} | {'yes' if g['pass'] == 'yes' else 'no'} |")
    return L + [""]


def main() -> None:
    data = Data()
    L = ["# Final-report experiments", "", "Generated by `scripts/final_report.py` from saved runs (`scripts/run_final.sh`, then `scripts/run_final2.sh`). Unfinished runs are skipped.", ""]
    for section in (grpo_section(data), given_section(data), probe_section(data), backend_section(data), exact_section()):
        L += section
    out = R / "lookahead_final.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
