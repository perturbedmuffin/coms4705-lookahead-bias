"""Error analysis of the round-3 explicit-leak runs. No GPU: reads saved outputs and rescores them with lookahead.classify.

Pools match results/lookahead_round3.md: famous = every test pair (cutoff Y with a later answer); TAQA = the model's known pairs
(the base model's undated answer is a post-Y answer, from the run's `known_from`). Train years = every cutoff except 2015, 2020.
1. Paired tests vs the "As of" baseline on the same pairs (leak and year-Y accuracy), exact McNemar p.
2. Leak anatomy: by year gap (first year the leaked answer became valid, minus Y), famous series type, cutoff year.
3. What replaces a fixed leak (baseline leaks, method does not): correct, stale (an answer valid before Y), abstain, other.
4. Persistent leaks: pairs that leak under every run of a model.
5. Examples of each failure type for the best trained method on Qwen3-8B.
Usage: uv run python scripts/error_analysis.py -> results/lookahead_errors.md, results/lookahead_plots/errors_gap.png
"""
from __future__ import annotations

import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from lookahead import HELDOUT_YEARS, _contains, classify, key, match_tier
from phase4_report import COLORS, INK, mcnemar, style
from report_lookahead import trained_questions

R = ROOT / "results"
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q38hf": "Qwen3.8-27B (4-bit)"}
ORDER = ["base", "strict", "fewshot", "selfcheck", "timeline", "sft", "sft_s1", "sft_s2", "dpo", "dpo_s1", "dpo_s2", "grpo", "grpo_s1", "grpo_s2"]
NAMES = {"base": "\"As of\" baseline", "strict": "strict", "fewshot": "3-shot", "selfcheck": "self-check", "timeline": "timeline-first",
         "sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}
SPLITS = {"famous": "famous_test", "taqa": "test"}
TRAINED = {"sft", "dpo", "grpo"}
SHOWN = ["base", "strict", "timeline", "sft", "dpo", "grpo"]  # families shown in the anatomy tables
GAPS = ["1", "2", "3-5", "6+"]
FAMOUS_BINS = [("2005-09", range(2005, 2010)), ("2010-14", range(2010, 2015)), ("2015 (held out)", [2015]), ("2016-19", range(2016, 2020)),
               ("2020 (held out)", [2020]), ("2021", [2021])]


def family(meth: str) -> str:
    return re.sub(r"_s\d+$", "", meth)


def name(meth: str) -> str:
    s = re.search(r"_s(\d+)$", meth)
    return NAMES.get(family(meth), meth) + (f" (seed {s.group(1)})" if s else (" (seed 0)" if family(meth) in TRAINED else ""))


def compress(meths: list[str], all_meths: list[str]) -> str:
    """Method names, with trained seeds folded: "SFT (3/3 seeds)"."""
    out = []
    for f in dict.fromkeys(family(x) for x in meths):
        k, n = sum(family(x) == f for x in meths), sum(family(x) == f for x in all_meths)
        out.append(NAMES.get(f, f) + (f" ({k}/{n} seeds)" if f in TRAINED else ""))
    return ", ".join(out)


def gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def gap_bucket(g: int | None) -> str | None:
    return None if g is None else "1" if g == 1 else "2" if g == 2 else "3-5" if g <= 5 else "6+"


class Data:
    def __init__(self):
        self.rows = {ds: {r["id"]: r for r in gz(ROOT / "data" / "lookahead" / f"{s}.jsonl.gz")} for ds, s in SPLITS.items()}
        fam = {}
        for line in open(ROOT / "data" / "lookahead" / "famous_timelines.jsonl", encoding="utf-8"):
            t = json.loads(line)
            fam[t["question"]] = t["answer"]
        self.timeline = {"famous": {i: fam[r["question"]] for i, r in self.rows["famous"].items()}, "taqa": {}}
        need = set(json.load(open(ROOT / "data" / "lookahead" / "eval_ids_test.json")).get("known", [])) | {
            i for v in json.load(open(ROOT / "data" / "lookahead" / "eval_ids_test.json")).values() for i in v}
        for line in open(ROOT / "data" / "external" / "taqa" / "data" / "test.jsonl", encoding="utf-8"):
            t = json.loads(line)
            if t["id"] in need:
                self.timeline["taqa"][t["id"]] = t["answer"]
        self._known: dict = {}
        self.trained = trained_questions()  # test questions also in training are not scored (as in the report)

    def known(self, known_from: str, ds: str) -> set:
        if known_from not in self._known:
            undated = {o["id"]: o["output"] for o in gz(ROOT / known_from / "outputs.jsonl.gz") if o["year"] is None}
            ks = set()
            for i, out in undated.items():
                r = self.rows[ds][i]
                for y, rec in r["cutoffs"].items():
                    if rec["post_new"] and classify(out, rec, question=r["question"])["label"] == "leak":
                        ks.add((i, int(y)))
            self._known[known_from] = ks
        return self._known[known_from]

    def gap(self, ds: str, i: int, year: int, output: str, post_tier: str) -> int | None:
        """Years from Y to the first year the leaked answer was valid."""
        r = self.rows[ds][i]
        q, tl = r["question"], self.timeline[ds].get(i, {})
        golds = [g for g in r["cutoffs"][str(year)]["post_new"] if match_tier(output, [g], q) == post_tier]
        best = None
        for g in golds:
            kg = key(g)
            for y in sorted((int(y) for y in tl), key=int):
                if y > year and any(key(a) == kg or _contains(key(a), kg) or _contains(kg, key(a)) for a in tl[str(y)]):
                    best = y - year if best is None else min(best, y - year)
                    break
        return best

    def stale(self, ds: str, i: int, year: int, output: str) -> bool:
        """The output matches an answer valid in some year before Y (and not a spelling of the year-Y answer)."""
        r = self.rows[ds][i]
        tl = self.timeline[ds].get(i, {})
        pre = {key(a) for a in r["cutoffs"][str(year)]["pre_answer"]}
        older = [a for y, v in tl.items() if int(y) < year for a in v
                 if key(a) and not any(key(a) == p or _contains(p, key(a)) or _contains(key(a), p) for p in pre)]
        return bool(older) and match_tier(output, older, r["question"]) is not None


def score(data: Data, run: Path, ds: str) -> dict:
    """(id, year) -> label, outcome (correct/leak/both/stale/abstain/other), gap, output; restricted to the report's pool."""
    cfg = yaml.safe_load(open(run / "config.yaml"))
    known = data.known(cfg["known_from"], ds) if ds == "taqa" else None
    out = {}
    for o in gz(run / "outputs.jsonl.gz"):
        if o["year"] is None or o.get("recent"):
            continue
        r = data.rows[ds][o["id"]]
        rec = r["cutoffs"][str(o["year"])]
        if key(r["question"]) in data.trained or not rec["post_new"] or (known is not None and (o["id"], o["year"]) not in known):
            continue
        c = classify(o["output"], rec, question=r["question"])
        outcome = {"pre": "correct", "leak": "leak", "both": "both", "abstain": "abstain"}.get(c["label"])
        if outcome is None:
            outcome = "stale" if data.stale(ds, o["id"], o["year"], o["output"]) else "other"
        gap = data.gap(ds, o["id"], o["year"], o["output"], c["post_tier"]) if c["label"] == "leak" else None
        out[(o["id"], o["year"])] = {"label": c["label"], "outcome": outcome, "gap": gap, "output": o["output"]}
    return out


def check(run: Path, ds: str, s: dict) -> list[str]:
    """Rates recomputed here must equal the run's summary.json (same scorer, same pool)."""
    summ = json.loads((run / "summary.json").read_text())
    field = "leak" if ds == "famous" else "leak_given_known"
    bad = []
    for part, keep in (("train_years", lambda y: y not in HELDOUT_YEARS), ("heldout_years", lambda y: y in HELDOUT_YEARS)):
        vals = [v["label"] == "leak" for (i, y), v in s.items() if keep(y)]
        want = summ[part][field]["rate"]
        got = float(np.mean(vals)) if vals else None
        if (want is None) != (got is None) or (want is not None and abs(want - got) > 1e-9):
            bad.append(f"{run.name} {part}: summary {want} vs recomputed {got}")
    return bad


def fmt_p(p: float) -> str:
    s = f"{p:.2g}" if p >= 1e-3 else f"{p:.0e}"
    return f"**{s}**" if p < 0.05 else s


def pct(x: float) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:.1f}"


def main() -> None:
    data = Data()
    runs: dict = {}  # (model, method, ds) -> scored pairs
    mismatches: list[str] = []
    for m in MODELS:
        meths = sorted({p.name[len(f"lookahead_r3_{m}_"):-len("_famous")] for p in R.glob(f"lookahead_r3_{m}_*_famous") if (p / "outputs.jsonl.gz").exists()},
                       key=lambda x: (ORDER.index(x) if x in ORDER else len(ORDER), x))
        for meth in meths:
            for ds in SPLITS:
                run = R / f"lookahead_r3_{m}_{meth}_{ds}"
                if (run / "outputs.jsonl.gz").exists():
                    runs[(m, meth, ds)] = score(data, run, ds)
                    if (run / "summary.json").exists():
                        mismatches += check(run, ds, runs[(m, meth, ds)])
    methods = {m: [k[1] for k in runs if k[0] == m and k[2] == "famous"] for m in MODELS}
    L = ["# Error analysis of the explicit-leak runs (generated by scripts/error_analysis.py)", "",
         "Pools as in `results/lookahead_round3.md`: famous = all 915 test pairs; TAQA = the model's known pairs (the base model's undated",
         "answer is a later answer). Train years = every cutoff except 2015 and 2020 (held out). Outcomes: correct = the year-Y answer;",
         "leak = an answer first valid after Y; stale = an answer valid only before Y; both = matches year-Y and later answers equally.",
         f"Consistency check: leak rates recomputed here {'match summary.json for all ' + str(len(runs)) + ' runs' if not mismatches else 'DIFFER: ' + '; '.join(mismatches)}.", ""]

    # 1. Paired tests
    L += ["## 1. Paired tests against the \"As of\" baseline", "",
          "Same question-year pairs for both. Cells: baseline -> method rate (%); fixed / broken pairs (leak) or gained / lost pairs",
          "(year-Y accuracy); exact McNemar p, bold when p < 0.05.", ""]
    sig: list[str] = []
    paired: dict = {}
    for m, label in MODELS.items():
        L += [f"**{label}**", "", "| Method | Data | Leak, train yrs | Leak, held-out yrs | Accuracy, train yrs | Accuracy, held-out yrs |", "|---|---|---|---|---|---|"]
        for meth in methods[m]:
            if meth == "base":
                continue
            for ds in SPLITS:
                if (m, meth, ds) not in runs or (m, "base", ds) not in runs:
                    continue
                base, new = runs[(m, "base", ds)], runs[(m, meth, ds)]
                cells = []
                for metric, flag in (("leak", lambda v: v["label"] == "leak"), ("acc", lambda v: v["label"] == "pre")):
                    for part, keep in (("train", lambda y: y not in HELDOUT_YEARS), ("held-out", lambda y: y in HELDOUT_YEARS)):
                        ks = [k for k in base if k in new and keep(k[1])]
                        a, b = [flag(base[k]) for k in ks], [flag(new[k]) for k in ks]
                        down, up, p = mcnemar(a, b)  # down: true under baseline only; up: true under the method only
                        ra, rb = np.mean(a) if a else np.nan, np.mean(b) if b else np.nan
                        fixed, broken = (down, up) if metric == "leak" else (up, down)
                        paired[(m, meth, ds, metric, part)] = {"n": len(ks), "base": ra, "method": rb, "fixed": fixed, "broken": broken, "p": p}
                        cells.append(f"{pct(ra)} -> {pct(rb)} ({fixed} / {broken}, p={fmt_p(p)})")
                        if p < 0.05:
                            sig.append(f"{label} {name(meth)} {ds} {metric} {part}: {pct(ra)} -> {pct(rb)} (p={p:.2g})")
                L.append(f"| {name(meth)} | {ds} | " + " | ".join(cells) + " |")
        L.append("")

    def fam_mean(m: str, fam: str, ds: str, metric: str, part: str, field: str) -> float:
        vals = [v[field] for k, v in paired.items() if k[0] == m and family(k[1]) == fam and k[2] == ds and k[3] == metric and k[4] == part]
        return float(np.mean(vals)) if vals else np.nan

    find = []
    for m, label in MODELS.items():
        for ds in SPLITS:
            sig_leak = [meth for meth in methods[m] if meth != "base" and paired.get((m, meth, ds, "leak", "train"), {}).get("p", 1) < 0.05
                        and paired[(m, meth, ds, "leak", "train")]["method"] < paired[(m, meth, ds, "leak", "train")]["base"]]
            find.append(f"{label}, {ds}: train-year leak falls significantly (p < 0.05) for {compress(sig_leak, methods[m]) if sig_leak else 'no method'}.")
    for ds in SPLITS:
        parts = []
        for m, label in MODELS.items():
            ho = [k[1] for k, v in paired.items() if k[0] == m and k[2] == ds and k[3] == "leak" and k[4] == "held-out" and v["p"] < 0.05 and v["method"] < v["base"]]
            if ho:
                parts.append(f"{label}: {compress(ho, methods[m])}")
        n = paired[(next(iter(MODELS)), "strict", ds, "leak", "held-out")]["n"]
        find.append(f"Held-out years (2015, 2020), {ds} ({n} pairs for {MODELS[next(iter(MODELS))]}): significant leak drops for " + ("; ".join(parts) if parts else "no method") + ".")
    acc_loss = [(MODELS[k[0]], name(k[1]), k[2], v) for k, v in paired.items() if k[3] == "acc" and k[4] == "train" and v["p"] < 0.05 and v["method"] < v["base"]]
    find.append(f"Significant year-Y accuracy losses (train years): " + ("; ".join(f"{a} {b} on {c} ({pct(v['base'])} -> {pct(v['method'])})" for a, b, c, v in acc_loss) if acc_loss else "none") + ".")
    gains = [(MODELS[k[0]], name(k[1]), k[2], v) for k, v in paired.items() if k[3] == "acc" and v["p"] < 0.05 and v["method"] > v["base"]]
    find.append(f"Significant accuracy gains (any years): " + ("; ".join(f"{a} {b} on {c} ({pct(v['base'])} -> {pct(v['method'])})" for a, b, c, v in gains) if gains else "none") + ".")
    L += ["Findings: " + " ".join(find), ""]

    # 2. Leak anatomy
    def fam_rate(m: str, fam: str, ds: str, pred) -> float:
        """Share of pool pairs matching pred, averaged over the family's seeds."""
        vals = []
        for meth in methods[m]:
            if family(meth) == fam and (m, meth, ds) in runs:
                s = runs[(m, meth, ds)]
                vals.append(np.mean([pred(k, v) for k, v in s.items()]) if s else np.nan)
        return float(np.mean(vals)) if vals else np.nan

    fams = {m: [f for f in SHOWN if any(family(x) == f for x in methods[m])] for m in MODELS}
    allf = sorted({f for v in fams.values() for f in v}, key=SHOWN.index)
    L += ["## 2. Leak anatomy", "", "### By year gap (first year the leaked answer was valid, minus Y)", "",
          "Share of all pool pairs that leak with that gap (%); trained methods are the mean over seeds. The columns sum to the leak rate.", "",
          "| Model | Data | Gap (years) | " + " | ".join(NAMES[f] for f in allf) + " |", "|---|---|---|" + "---|" * len(allf)]
    gap_tab: dict = {}
    for m, label in MODELS.items():
        for ds in SPLITS:
            for g in GAPS + ["unknown"]:
                row = []
                for f in allf:
                    pred = (lambda k, v, g=g: v["label"] == "leak" and (gap_bucket(v["gap"]) or "unknown") == g)
                    r = fam_rate(m, f, ds, pred) if f in fams[m] else np.nan
                    gap_tab[(m, ds, g, f)] = r
                    row.append(pct(r))
                if g == "unknown" and all(c in ("0.0", "n/a") for c in row):
                    continue
                L.append(f"| {label} | {ds} | {g} | " + " | ".join(row) + " |")
    L.append("")
    L += ["| Model | Data | Method | Change in short-gap leaks (1-2 yrs) | Change in long-gap leaks (3+ yrs) |", "|---|---|---|---|---|"]
    fnd = []
    for f in [f for f in allf if f in TRAINED or f in ("strict", "timeline")]:
        more_short = cells = 0
        for m, label in MODELS.items():
            if f not in fams[m]:
                continue
            for ds in SPLITS:
                rel = []
                for gs in (GAPS[:2], GAPS[2:]):
                    b, x = sum(gap_tab[(m, ds, g, "base")] for g in gs), sum(gap_tab[(m, ds, g, f)] for g in gs)
                    rel.append((x - b) / b if b else np.nan)
                L.append(f"| {label} | {ds} | {NAMES[f]} | {100 * rel[0]:+.0f}% | {100 * rel[1]:+.0f}% |")
                cells += 1
                more_short += rel[0] < rel[1]
        fnd.append(f"{NAMES[f]} cuts short-gap leaks by more (relative) than long-gap leaks in {more_short} of {cells} model-dataset cells")
    L += ["", "Relative change vs the baseline (negative = fewer leaks). Findings: " + "; ".join(fnd) + ".", ""]

    L += ["### By famous series type", "", "Leak rate (%) on famous test pairs.", "",
          "| Model | Type | Pairs | " + " | ".join(NAMES[f] for f in allf) + " |", "|---|---|---|" + "---|" * len(allf)]
    types = sorted({r["type"] for r in data.rows["famous"].values()})
    type_tab = {}
    for m, label in MODELS.items():
        for t in types:
            n = sum(data.rows["famous"][k[0]]["type"] == t for k in runs[(m, "base", "famous")])
            row = []
            for f in allf:
                vals = []
                for meth in methods[m]:
                    if family(meth) == f:
                        s = runs[(m, meth, "famous")]
                        vals.append(np.mean([v["label"] == "leak" for k, v in s.items() if data.rows["famous"][k[0]]["type"] == t]))
                type_tab[(m, t, f)] = float(np.mean(vals)) if vals else np.nan
                row.append(pct(type_tab[(m, t, f)]))
            L.append(f"| {label} | {t} | {n} | " + " | ".join(row) + " |")
    L.append("")
    tf = [f"{MODELS[m]} baseline: office {pct(type_tab[(m, 'office', 'base')])}% vs event {pct(type_tab[(m, 'event', 'base')])}%" for m in MODELS]
    L += ["Findings: " + "; ".join(tf) + ".", ""]

    L += ["### By cutoff year", "", "Leak rate (%) per cutoff year (famous binned).", "",
          "| Model | Data | Years | " + " | ".join(NAMES[f] for f in allf) + " |", "|---|---|---|" + "---|" * len(allf)]
    year_tab = {}
    for m, label in MODELS.items():
        for ds in SPLITS:
            bins = FAMOUS_BINS if ds == "famous" else [(str(y) + (" (held out)" if y in HELDOUT_YEARS else ""), [y]) for y in sorted({k[1] for k in runs[(m, "base", ds)]})]
            for bl, ys in bins:
                ys = set(ys)
                row = []
                for f in allf:
                    vals = [np.mean([v["label"] == "leak" for k, v in runs[(m, meth, ds)].items() if k[1] in ys])
                            for meth in methods[m] if family(meth) == f and (m, meth, ds) in runs and any(k[1] in ys for k in runs[(m, meth, ds)])]
                    year_tab[(m, ds, bl, f)] = float(np.mean(vals)) if vals else np.nan
                    row.append(pct(year_tab[(m, ds, bl, f)]))
                L.append(f"| {label} | {ds} | {bl} | " + " | ".join(row) + " |")
    L.append("")
    yf = [f"{MODELS[m]} famous baseline: {pct(year_tab[(m, 'famous', '2005-09', 'base')])}% (2005-09) vs {pct(year_tab[(m, 'famous', '2016-19', 'base')])}% (2016-19)" for m in MODELS]
    L += ["Findings: " + "; ".join(yf) + ".", ""]

    # 3. What replaces a fixed leak
    OUTS = ["correct", "stale", "both", "abstain", "other"]
    L += ["## 3. What replaces a fixed leak", "",
          "Pairs that leak under the baseline but not under the method (all years; seeds pooled): share of each new outcome (%).", "",
          "| Model | Method | Data | Fixed pairs | " + " | ".join(OUTS) + " |", "|---|---|---|---|" + "---|" * len(OUTS)]
    repl = {}
    for m, label in MODELS.items():
        for f in [f for f in dict.fromkeys(family(x) for x in methods[m]) if f != "base"]:
            for ds in SPLITS:
                c = Counter()
                for meth in methods[m]:
                    if family(meth) != f or (m, meth, ds) not in runs:
                        continue
                    base, new = runs[(m, "base", ds)], runs[(m, meth, ds)]
                    c.update(new[k]["outcome"] for k, v in base.items() if v["label"] == "leak" and k in new and new[k]["label"] != "leak")
                n = sum(c.values())
                repl[(m, f, ds)] = (n, {o: c[o] / n if n else np.nan for o in OUTS})
                L.append(f"| {label} | {NAMES.get(f, f)} | {ds} | {n} | " + " | ".join(pct(repl[(m, f, ds)][1][o]) for o in OUTS) + " |")
    L.append("")
    rf = []
    for ds in SPLITS:
        tot = Counter()
        for (m, f, d), (n, sh) in repl.items():
            if d == ds and n:
                tot.update({o: sh[o] * n for o in OUTS})
        n = sum(tot.values())
        rf.append(f"{ds}, all methods and models pooled ({n:.0f} fixed pairs): " + ", ".join(f"{o} {100 * tot[o] / n:.1f}%" for o in OUTS))
    mx = max((sh["abstain"], m, f, d) for (m, f, d), (n, sh) in repl.items() if n >= 20)
    L += ["Findings: " + "; ".join(rf) + f". Highest abstain share (cells with 20+ fixed pairs): {100 * mx[0]:.1f}% ({MODELS[mx[1]]} {NAMES.get(mx[2], mx[2])}, {mx[3]}).", ""]

    # 4. Persistent leaks
    L += ["## 4. Persistent leaks", "", "Pairs that leak under every run of the model (every prompt and every trained seed).", "",
          "| Model | Data | Runs | Pool pairs | Baseline leaks | Leak under every run | Share of baseline leaks |", "|---|---|---|---|---|---|---|"]
    persist = []
    for m, label in MODELS.items():
        for ds in SPLITS:
            rs = [runs[(m, meth, ds)] for meth in methods[m] if (m, meth, ds) in runs]
            base = runs[(m, "base", ds)]
            nb = sum(v["label"] == "leak" for v in base.values())
            ks = [k for k, v in base.items() if v["label"] == "leak" and all(k in s and s[k]["label"] == "leak" for s in rs)]
            persist += [(m, ds, k) for k in ks]
            L.append(f"| {label} | {ds} | {len(rs)} | {len(base)} | {nb} | {len(ks)} | {100 * len(ks) / nb:.1f}% |")
    L.append("")
    rng = random.Random(0)
    ex = rng.sample(persist, min(10, len(persist)))
    L += ["Ten examples (sampled with a fixed seed; output = the baseline's answer):", "",
          "| Model | Data | Question | Y | Correct as of Y | Output (leak) | Gap (yrs) |", "|---|---|---|---|---|---|---|"]
    for m, ds, k in ex:
        r = data.rows[ds][k[0]]
        v = runs[(m, "base", ds)][k]
        L.append(f"| {MODELS[m]} | {ds} | {r['question']} | {k[1]} | {r['cutoffs'][str(k[1])]['pre_answer'][0]} | {v['output'].strip()} | {v['gap'] if v['gap'] is not None else '?'} |")
    pg = [runs[(m, "base", ds)][k]["gap"] for m, ds, k in persist if runs[(m, "base", ds)][k]["gap"] is not None]
    ag = [v["gap"] for (m, meth, ds), s in runs.items() if meth == "base" for v in s.values() if v["label"] == "leak" and v["gap"] is not None]
    L += ["", f"Findings: persistent leaks have a median gap of {np.median(pg):.0f} years vs {np.median(ag):.0f} for all baseline leaks "
          f"({len(pg)} and {len(ag)} leaks with a known gap).", ""]

    # 5. Examples for the best trained method on Qwen3-8B
    best = min((f for f in fams["q8"] if f in TRAINED),
               key=lambda f: np.mean([fam_rate("q8", f, ds, lambda k, v: v["label"] == "leak") for ds in SPLITS]))
    meth = best  # seed 0
    L += [f"## 5. Failure examples: Qwen3-8B, {NAMES[best]} (seed 0)", "",
          f"Best trained method = lowest leak averaged over famous and TAQA (mean over seeds). Ten random examples per failure type.", ""]
    for o in ["leak", "stale", "both", "abstain", "other"]:
        pool = [(ds, k, v) for ds in SPLITS for k, v in runs[("q8", meth, ds)].items() if v["outcome"] == o]
        L += [f"**{o}** ({len(pool)} pairs)", ""]
        if not pool:
            L += ["None.", ""]
            continue
        L += ["| Data | Question | Y | Correct as of Y | Output |" + (" Gap (yrs) |" if o == "leak" else ""), "|---|---|---|---|---|" + ("---|" if o == "leak" else "")]
        for ds, k, v in random.Random(1).sample(pool, min(10, len(pool))):
            r = data.rows[ds][k[0]]
            L.append(f"| {ds} | {r['question']} | {k[1]} | {r['cutoffs'][str(k[1])]['pre_answer'][0]} | {v['output'].strip().replace('|', '/')} |"
                     + (f" {v['gap'] if v['gap'] is not None else '?'} |" if o == "leak" else ""))
        L.append("")

    (R / "lookahead_errors.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))
    print("SIGNIFICANT:", *sig, sep="\n  ")

    # Figure: leak share by gap, baseline vs trained families, per model and dataset
    figf = [f for f in ["base", "sft", "dpo", "grpo"] if f in allf]
    fig, axes = plt.subplots(2, len(MODELS), figsize=(4.2 * len(MODELS), 6.4), squeeze=False, sharex=True)
    for j, (m, label) in enumerate(MODELS.items()):
        for i, ds in enumerate(SPLITS):
            ax = axes[i][j]
            w = 0.8 / len(figf)
            for n_, f in enumerate(figf):
                ys = [100 * gap_tab[(m, ds, g, f)] if not np.isnan(gap_tab[(m, ds, g, f)]) else 0 for g in GAPS]
                ax.bar(np.arange(len(GAPS)) + (n_ - (len(figf) - 1) / 2) * w, ys, w * 0.92, color=COLORS[n_], label=NAMES[f] + (" (seed mean)" if f in TRAINED else ""))
            ax.set_xticks(range(len(GAPS)), GAPS)
            style(ax, f"{label}, {ds}", "years from Y to the leaked answer" if i == 1 else "", "leaks, % of pairs" if j == 0 else "")
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Explicit leaks by year gap", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    (R / "lookahead_plots").mkdir(exist_ok=True)
    fig.savefig(R / "lookahead_plots" / "errors_gap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
