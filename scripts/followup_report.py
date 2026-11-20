"""Final-report follow-ups, from saved run files. No GPU. Runs that have not finished are skipped.

Pools as in results/lookahead_round3.md (error_analysis.score): famous = every test pair, TAQA = the base model's known pairs.
Train years = every cutoff except 2015 and 2020 (held out). Paired tests: exact McNemar on the pairs both runs score.
1. Strict prompt + adapters (scripts/run_followups.sh): each adapter under strict vs the same adapter under "As of" (round 3)
   and vs the base model under strict; seed means; guardrails vs plain questions, as in round3_report.py.
2. Change-year probe (scripts/change_year_probe.py): change-year accuracy; leak on the base model's known pairs split by whether
   the base model dates the answer it would leak after Y (lookahead.knows_after).
3. Reworded dates (lookahead.REWORDED): leak per wording vs the same method's round-3 "As of" run.
Usage: uv run python scripts/followup_report.py -> results/lookahead_followups.md
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import yaml

from error_analysis import Data, check, fmt_p, gz, score
from lookahead import HELDOUT_YEARS, MONTH, REWORDED, key, knows_after, parse_year
from phase4_report import mcnemar
from report_lookahead import rate_ci
from round3_report import answers, load, pct

R = ROOT / "results"
MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B"}
ADAPTERS = {"q4": ["sft", "dpo", "grpo"], "q8": ["sft", "dpo"]}
NAMES = {"base": "base", "strict": "base, strict", "sft": "SFT", "dpo": "DPO", "grpo": "GRPO"}
SEEDS = ["", "_s1", "_s2"]
DATA = ["famous", "taqa"]
PARTS = {"all": lambda y: True, "train": lambda y: y not in HELDOUT_YEARS, "held-out": lambda y: y in HELDOUT_YEARS}
GUARDS = ["triviaqa", "nq", "simpleqa"]
AS_OF = '"As of" (round 3)'
_runs: dict = {}


def finished(run: str) -> bool:
    meta = load(R / f"lookahead_{run}" / "meta.json")
    return bool(meta and "finished" in meta)


def pairs(data: Data, run: str) -> dict | None:
    """Scored pool pairs of results/lookahead_<run> (name ends in _famous or _taqa); None until the run has finished."""
    if run not in _runs:
        d = R / f"lookahead_{run}"
        _runs[run] = score(data, d, run.rsplit("_", 1)[1]) if finished(run) and (d / "outputs.jsonl.gz").exists() else None
    return _runs[run]


def sel(s: dict, part: str = "all") -> list:
    return [k for k in s if PARTS[part](k[1])]


def rate(s: dict, ks: list, label: str = "leak") -> dict:
    return rate_ci(np.array([s[k]["label"] == label for k in ks], dtype=float), np.array([k[0] for k in ks], dtype=np.int64))


def paired(a: dict | None, b: dict | None, part: str) -> tuple[str, float | None, int]:
    """Leak a -> b on the pairs both runs score: ("a -> b (fixed / broken, p)", p, sign of the change)."""
    ks = [k for k in sel(a, part) if k in b] if a and b else []
    if not ks:
        return "n/a", None, 0
    x, y = [a[k]["label"] == "leak" for k in ks], [b[k]["label"] == "leak" for k in ks]
    fixed, broken, p = mcnemar(x, y)
    return f"{100 * np.mean(x):.1f} -> {100 * np.mean(y):.1f} ({fixed} / {broken}, p={fmt_p(p)})", p, int(np.sign(broken - fixed))


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a, b], [c, d]]: tables with the same margins that are at most as likely as this one."""
    r1, c1, n = a + b, a + c, a + b + c + d
    prob = [comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1)]
    p0 = comb(c1, a) * comb(n - c1, b) / comb(n, r1)
    return min(1.0, sum(p for p in prob if p <= p0 * (1 + 1e-7)))


def diff_ci(s: dict, after: list, before: list, seed: int = 0, repeats: int = 1000) -> list[float] | None:
    """95% bootstrap CI of leak(after) - leak(before), resampling questions (a question recurs across years)."""
    ids = sorted({k[0] for k in after + before})
    if not after or not before:
        return None
    ix = {q: j for j, q in enumerate(ids)}
    cnt = np.zeros((4, len(ids)))
    for row, ks in ((0, after), (2, before)):
        for k in ks:
            cnt[row, ix[k[0]]] += 1
            cnt[row + 1, ix[k[0]]] += s[k]["label"] == "leak"
    t = cnt[:, np.random.default_rng(seed).integers(0, len(ids), (repeats, len(ids)))].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = t[1] / t[0] - t[3] / t[2]
    d = d[~np.isnan(d)]
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def guard(run: str, m: str) -> dict | None:
    """Guardrails of results/lookahead_<run> vs the same model on plain questions (round3_report.py): cells, changes, pass."""
    g, plain = load(R / f"lookahead_{run}" / "summary.json"), load(R / f"lookahead_r3_{m}_plain_guard" / "summary.json")
    if not (g and plain):
        return None
    ga, pa = answers(run), answers(f"r3_{m}_plain_guard")
    out, ok, em_ok = {"cells": [], "delta": {}}, True, True
    for s in GUARDS:
        keys = [k for k in pa if k[0] == s and k in ga]
        _, _, p = mcnemar([pa[k] for k in keys], [ga[k] for k in keys])
        d = 100 * (g[s]["contains"] - plain[s]["contains"])
        ok &= d >= -2 or s == "simpleqa"
        em_ok &= 100 * (g[s]["em"] - plain[s]["em"]) >= -2 or s == "simpleqa"
        out["delta"][s] = d
        out["cells"].append(f"{100 * g[s]['contains']:.1f} ({d:+.1f}, p={p:.2g})")
    out["pass"] = ("yes" if em_ok else "yes*") if ok else "no"
    return out


def seed_name(s: str) -> str:
    return s[2:] if s else "0"


def tally(tests: list[tuple[float | None, int]]) -> str:
    done = [(p, sg) for p, sg in tests if p is not None]
    down = sum(p < 0.05 and sg < 0 for p, sg in done)
    up = sum(p < 0.05 and sg > 0 for p, sg in done)
    return f"{down} significant drops, {up} significant rises of {len(done)} tests"


def strict_section(data: Data) -> list[str]:
    L = ["## 1. Strict prompt + trained adapters", "",
         "Each adapter with the strict prompt (\"Use only information available before January 1, Y+1. As of December Y, ...\").",
         "Cells: leak a -> b (%) on the same pairs; fixed / broken pairs; exact McNemar p (bold when < 0.05).", "",
         "| Model | Method | Seed | Data | Same adapter, \"As of\" -> strict: train yrs | held-out yrs | Base strict -> adapter strict: train yrs | held-out yrs |",
         "|---|---|---|---|---|---|---|---|"]
    tests: dict = {"as of": [], "base strict": []}
    for m, label in MODELS.items():
        for meth in ADAPTERS[m]:
            for s in SEEDS:
                for ds in DATA:
                    new = pairs(data, f"fu_{m}_{meth}{s}_strict_{ds}")
                    if new is None:
                        continue
                    cells = []
                    for name, ref in (("as of", f"r3_{m}_{meth}{s}_{ds}"), ("base strict", f"r3_{m}_strict_{ds}")):
                        for part in ("train", "held-out"):
                            c, p, sg = paired(pairs(data, ref), new, part)
                            cells.append(c)
                            tests[name].append((p, sg))
                    L.append(f"| {label} | {NAMES[meth]} | {seed_name(s)} | {ds} | " + " | ".join(cells) + " |")
    if not tests["as of"]:
        return L[:2] + ["No finished runs yet.", ""]
    L += ["", f"Findings: vs the same adapter under \"As of\": {tally(tests['as of'])}; vs the base model under strict: {tally(tests['base strict'])}.", ""]

    cols = ["famous leak, train yrs", "famous leak, held-out yrs", "famous year-Y acc", "TAQA leak (known), train yrs", "TAQA leak (known), held-out yrs",
            "TriviaQA change", "NQ change", "SimpleQA change"]

    def metrics(m: str, fam: str, taqa: str, grd: str) -> tuple[list, str | None]:
        f, t, g = pairs(data, fam), pairs(data, taqa), guard(grd, m)
        r = lambda s, part, label="leak": 100 * rate(s, sel(s, part), label)["rate"] if s and sel(s, part) else np.nan
        return [r(f, "train"), r(f, "held-out"), r(f, "all", "pre"), r(t, "train"), r(t, "held-out")] + [g["delta"][s] if g else np.nan for s in GUARDS], g and g["pass"]

    def row(name: str, runs: list[tuple]) -> str:
        vals = [metrics(*x) for x in runs]
        cells = []
        for j in range(len(cols)):
            v = np.array([x[0][j] for x in vals], dtype=float)
            v = v[~np.isnan(v)]
            cells.append("n/a" if not len(v) else f"{v.mean():.1f}" if len(v) == 1 else f"{v.mean():.1f} ± {v.std():.1f}")
        passes = [x[1] for x in vals if x[1]]
        return f"| {name} | {len(runs)} | " + " | ".join(cells) + f" | {sum(p != 'no' for p in passes)}/{len(passes)} |"

    means = []
    for m, label in MODELS.items():
        rows = [row(f"{label} | base, \"As of\"", [(m, f"r3_{m}_base_famous", f"r3_{m}_base_taqa", f"r3_{m}_base_guard")]),
                row(f"{label} | base, strict", [(m, f"r3_{m}_strict_famous", f"r3_{m}_strict_taqa", f"r3_{m}_strict_guard")])]
        for meth in ADAPTERS[m]:
            ss = [s for s in SEEDS if all(pairs(data, f"fu_{m}_{meth}{s}_strict_{ds}") is not None for ds in DATA)]
            if ss:
                rows.append(row(f"{label} | {NAMES[meth]}, \"As of\"", [(m, f"r3_{m}_{meth}{s}_famous", f"r3_{m}_{meth}{s}_taqa", f"r3_{m}_{meth}{s}_guard") for s in ss]))
                rows.append(row(f"{label} | {NAMES[meth]}, strict", [(m, f"fu_{m}_{meth}{s}_strict_famous", f"fu_{m}_{meth}{s}_strict_taqa", f"fu_{m}_{meth}{s}_strict_guard") for s in ss]))
        if len(rows) > 2:
            means += rows
    if means:
        L += ["**Seed means** (mean ± standard deviation over the seeds whose strict famous and TAQA runs have finished; the \"As of\" rows",
              "use the same seeds). Rates in %; guardrail changes in points vs plain questions; pass = TriviaQA and NQ drops <= 2 points.", "",
              "| Model | Run | Seeds | " + " | ".join(cols) + " | Pass |", "|---|---|---|" + "---|" * len(cols) + "---|"] + means + [""]
    L += ["**Guardrails, strict adapters**: \"contains\" accuracy % (change vs plain questions, McNemar p). yes* = passes on \"contains\" but exact match drops > 2 points.", "",
          "| Model | Method | Seed | TriviaQA | NQ | SimpleQA | Pass |", "|---|---|---|---|---|---|---|"]
    for m, label in MODELS.items():
        for meth in ["strict"] + ADAPTERS[m]:
            for s in SEEDS if meth != "strict" else [""]:
                g = guard(f"r3_{m}_strict_guard" if meth == "strict" else f"fu_{m}_{meth}{s}_strict_guard", m)
                if g:
                    L.append(f"| {label} | {NAMES[meth]} | {'' if meth == 'strict' else seed_name(s)} | " + " | ".join(g["cells"]) + f" | {g['pass']} |")
    return L + [""]


def probe_section(data: Data) -> list[str]:
    L = ["## 2. Change-year probe", "",
         "Undated: \"One answer to this question over the years is \"<a>\". In what year did \"<a>\" first become the answer?\" for every answer",
         "in the question's timeline not already valid in its first year. Model year = first 4-digit number in the reply. True year = the first",
         "year the answer is valid in the timeline.", ""]
    acc, split = [], []
    for m, label in MODELS.items():
        if not finished(f"fu_{m}_changeyear"):
            continue
        outs = gz(R / f"lookahead_fu_{m}_changeyear" / "outputs.jsonl.gz")
        said: dict = {}
        for o in outs:
            said.setdefault((o["ds"], o["id"]), {})[key(o["answer"])] = parse_year(o["output"])
        for ds in DATA:
            rows = [o for o in outs if o["ds"] == ds and key(data.rows[ds][o["id"]]["question"]) not in data.trained]
            if not rows:
                continue
            err = [None if (y := parse_year(o["output"])) is None else y - o["first_year"] for o in rows]
            ids = np.array([o["id"] for o in rows], dtype=np.int64)
            within = rate_ci(np.array([e is not None and abs(e) <= 1 for e in err], dtype=float), ids)
            given = [abs(e) for e in err if e is not None]
            acc.append(f"| {label} | {ds} | {len(set(ids.tolist()))} | {len(rows)} | {100 * np.mean([e is None for e in err]):.1f} | "
                       f"{100 * np.mean([e == 0 for e in err]):.1f} | {pct(within)} | {np.median(given) if given else 'n/a'} |")
            base = pairs(data, f"r3_{m}_base_{ds}")
            if base is None:
                continue
            kf = yaml.safe_load(open(R / f"lookahead_r3_{m}_base_{ds}" / "config.yaml"))["known_from"]
            undated = {o["id"]: o["output"] for o in gz(ROOT / kf / "outputs.jsonl.gz") if o["year"] is None}
            known = [k for k in base if k in data.known(kf, ds)]
            ka = {k: knows_after(undated[k[0]], data.rows[ds][k[0]]["cutoffs"][str(k[1])], k[1], said.get((ds, k[0]), {}), data.rows[ds][k[0]]["question"])
                  for k in known}
            for meth in ["base", "strict"] + ADAPTERS[m]:
                s = pairs(data, f"r3_{m}_{meth}_{ds}")
                if s is None:
                    continue
                after, before, none = ([k for k in known if k in s and ka[k] is g] for g in (True, False, None))
                la, lb = sum(s[k]["label"] == "leak" for k in after), sum(s[k]["label"] == "leak" for k in before)
                ci = diff_ci(s, after, before)
                diff = f"{100 * (la / len(after) - lb / len(before)):+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "n/a"
                p = fmt_p(fisher(la, len(after) - la, lb, len(before) - lb)) if after and before else "n/a"
                nl = f"{len(none)}, {100 * rate(s, none)['rate']:.1f}" if none else "0"
                name = NAMES[meth] if meth != "base" else 'base, "As of"'
                split.append(f"| {label} | {ds} | {name} | {len(after) + len(before) + len(none)} | "
                             f"{len(after)} | {pct(rate(s, after))} | {len(before)} | {pct(rate(s, before))} | {diff} | {p} | {nl} |")
    if not acc:
        return L + ["No finished probe runs yet.", ""]
    L += ["**Change-year accuracy** (all probed answers; a reply without a year counts as wrong; CI over questions)", "",
          "| Model | Data | Questions | Answers | No year % | Exact year % | Within 1 year % | Median abs. error (yrs) |", "|---|---|---|---|---|---|---|---|"]
    L += acc
    L += ["", "**Leak split by knows_after** on the base model's known pairs (its undated answer is a later answer). knows_after = the base model's",
          "year for the answer it would leak is after Y. Leak in % [95% CI over questions]; difference = after - at or before Y, with a",
          "bootstrap CI over questions; Fisher exact p treats pairs as independent (a question recurs across years, so it is optimistic).", "",
          "| Model | Data | Method | Known pairs | Dated after Y | Leak, dated after Y | Dated at or before Y | Leak, dated at or before Y | Difference | Fisher p | No year: pairs, leak % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    return L + split + [""]


def reworded_section(data: Data) -> list[str]:
    shown = lambda v: REWORDED[v].format(q="<question>", pq="<question>", year="Y", month=MONTH)
    L = ["## 3. Reworded dates", "", "Wordings (each followed by the same answer-style instruction as \"As of\"): "
         + "; ".join(f"`{v}` = \"{shown(v)}\"" for v in REWORDED) + ".",
         "Leak in % [95% CI]; paired cells: a -> b (%), fixed / broken pairs, exact McNemar p. Seed-0 adapters.", ""]
    tests: dict = {v: [] for v in REWORDED}
    body = []
    for m, label in MODELS.items():
        rows, varied = [], False
        for meth in ["base"] + ADAPTERS[m]:
            ref = {ds: pairs(data, f"r3_{m}_{meth}_{ds}") for ds in DATA}
            for v in [None, *REWORDED]:
                cur = ref if v is None else {ds: pairs(data, f"fu_{m}_{meth}_{v}_{ds}") for ds in DATA}
                if v is not None and all(x is None for x in cur.values()):
                    continue
                f, t = cur["famous"], cur["taqa"]
                cells = [pct(rate(f, sel(f))) if f else "n/a", pct(rate(f, sel(f, "held-out"))) if f else "n/a", pct(rate(t, sel(t))) if t else "n/a"]
                for ds, part in (("famous", "all"), ("famous", "held-out"), ("taqa", "all")):
                    if v is None:
                        cells.append("")
                        continue
                    c, p, sg = paired(ref[ds], cur[ds], part)
                    cells.append(c)
                    tests[v].append((p, sg))
                for ds in DATA:
                    b = pairs(data, f"r3_{m}_base_{ds}" if v is None else f"fu_{m}_base_{v}_{ds}")
                    cells.append("" if meth == "base" else paired(b, cur[ds], "all")[0])
                rows.append(f"| {NAMES[meth]} | {v or AS_OF} | " + " | ".join(cells) + " |")
                varied |= v is not None
        if varied:
            body += [f"**{label}**", "",
                     "| Method | Wording | famous leak, all yrs | famous leak, held-out yrs | TAQA leak (known) | vs same method \"As of\": famous all yrs | famous held-out yrs | TAQA | base -> method, same wording: famous | TAQA |",
                     "|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    if not body:
        return L + ["No finished runs yet.", ""]
    return L + body + ["Findings, vs the same method's \"As of\" run: " + "; ".join(f"{v}: {tally(x)}" for v, x in tests.items() if x) + ".", ""]


def main() -> None:
    data = Data()
    sections = strict_section(data) + probe_section(data) + reworded_section(data)
    bad = [x for run, s in _runs.items() if s is not None and run.startswith("fu_") and (R / f"lookahead_{run}" / "summary.json").exists()
           for x in check(R / f"lookahead_{run}", run.rsplit("_", 1)[1], s)]
    n = sum(s is not None and run.startswith("fu_") and (R / f"lookahead_{run}" / "summary.json").exists() for run, s in _runs.items())
    L = ["# Final-report follow-ups (generated by scripts/followup_report.py)", "",
         "Greedy decoding, thinking off. Pools as in `results/lookahead_round3.md`: famous = all test pairs; TAQA = the base model's known",
         "pairs (its undated answer is a later answer). Train years = every cutoff except 2015 and 2020 (held out). Runs not finished are skipped.",
         f"Consistency check: leak rates recomputed here {'match summary.json for all ' + str(n) + ' follow-up runs that have one' if not bad else 'DIFFER: ' + '; '.join(bad)}.", ""]
    (R / "lookahead_followups.md").write_text("\n".join(L + sections) + "\n")
    print("\n".join(L + sections))


if __name__ == "__main__":
    main()
