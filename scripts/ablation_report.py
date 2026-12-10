"""Ablations of the two best methods (scripts/run_ablation.sh; configs and pair files from scripts/make_ablation_configs.py), from
saved run files. No GPU. Section 1: strict-instruction variants on Qwen3-4B and Qwen3-8B vs the round-3 strict instruction and the
baseline. Section 2: Qwen3-4B SFT + replay variants (3 seeds) vs round-3 SFT. Same pools, splits, paired tests and guardrail rule
as results/lookahead_lr.md (helpers reused from final_report.py and followup_report.py). Unfinished runs are skipped.
Usage: uv run python scripts/ablation_report.py -> results/lookahead_ablation.md
"""
from __future__ import annotations

import numpy as np

from final_report import DATA, GUARDS, OUTCOMES, ROOT, R, SEEDS, guard_vs, ms, shares  # first: sets sys.path
from error_analysis import Data
from followup_report import finished, guard, pairs, paired, rate, sel
from lookahead import STRICT_VARIANTS

MODELS = {"q4": "Qwen3-4B", "q8": "Qwen3-8B"}
PROMPTS = {"base": "\"As of\" (baseline)", "strict": "strict (round 3)", **STRICT_VARIANTS}
SFT = {"r3": "SFT + replay (round 3)", "noreplay": "no replay", "random": "random TAQA pairs instead of known-only",
       "famousonly": "famous-event pairs only", "taqaonly": "TAQA pairs only"}
COLS = ["Famous leak, train yrs", "Famous leak, held-out", "Famous year-Y acc", "TAQA leak, train yrs", "TAQA leak, held-out",
        "TAQA year-Y acc", "TriviaQA", "NQ", "SimpleQA"]
P_COLS = ["Famous leak", "Famous year-Y acc", "TAQA leak", "TAQA year-Y acc", "TriviaQA", "NQ", "SimpleQA"]  # prompts: no training, all years
OUT_HEAD = " | ".join(f"{'Famous' if ds == 'famous' else 'TAQA'}: {o}" for ds in DATA for o in OUTCOMES)


def prompt_run(m: str, p: str, part: str) -> str:
    return f"r3_{m}_{p}_{part}" if p in ("base", "strict") else f"abl_{m}_{p}_{part}"


def sft_run(v: str, s: str, part: str) -> str:
    return f"r3_q4_sft{s}_{part}" if v == "r3" else f"abl_q4_sft_{v}{s}_{part}"


def metrics(f: dict, t: dict, parts: str = "split") -> list[float]:
    """Leak by year group and year-Y accuracy (all years), famous then TAQA; parts "all" gives one leak rate over all years."""
    r = lambda p, part, label="leak": 100 * rate(p, sel(p, part), label)["rate"] if p and sel(p, part) else np.nan
    leak = ["all"] if parts == "all" else ["train", "held-out"]
    return [x for d in (f, t) for x in [r(d, part) for part in leak] + [r(d, "all", "pre")]]


def prompt_section(data: Data) -> list[str]:
    L = ["## 1. Strict instruction", "",
         "One change at a time to \"Use only information available before January 1, Y+1. As of December Y, <question> Answer with only",
         "the answer, in a few words.\": strict_nodate drops \"As of December Y\" from the question; strict_noyear says \"Use only",
         "information available at that date.\"; strict_early / strict_late move the cutoff to January 1 of Y / Y+2. Scoring is",
         "unchanged: the year-Y answer is correct, an answer first true after Y is a leak. One run per prompt (greedy, vLLM). Guardrail",
         "changes in points vs plain questions (same model); pass = TriviaQA and NQ drops <= 2 points (yes* = on \"contains\" only).",
         "Nothing is trained here, so rates are over all test years.", "",
         "| Model | Prompt | " + " | ".join(P_COLS) + " | Pass |", "|---|---|" + "---|" * (len(P_COLS) + 1)]
    outc, tests = [], []
    for m, label in MODELS.items():
        ref = {p: {ds: pairs(data, prompt_run(m, p, ds)) for ds in DATA} for p in ("base", "strict")}
        for p, name in PROMPTS.items():
            f, t = (pairs(data, prompt_run(m, p, ds)) for ds in DATA)
            if not (f and t):
                continue
            g_run = prompt_run(m, p, "guard")
            g = guard(g_run, m) if finished(g_run) else None
            vals = metrics(f, t, "all") + ([g["delta"][s] for s in GUARDS] if g else [np.nan] * len(GUARDS))
            L.append(f"| {label} | {name} | " + " | ".join("n/a" if np.isnan(x) else f"{x:.1f}" for x in vals)
                     + f" | {g['pass'] if g else 'n/a'} |")
            outc.append(f"| {label} | {name} | " + " | ".join(f"{x:.1f}" for s in (f, t) for x in shares(s)) + " |")
            if p not in ref:
                cells = [paired(ref[r][ds], new, "all")[0] for r in ("base", "strict") for ds, new in (("famous", f), ("taqa", t))]
                tests.append(f"| {label} | {name} | " + " | ".join(cells) + " |")
    if not tests:
        return L[:2] + ["No finished ablation runs yet.", ""]
    return L + ["", "**Answer outcomes** (% of pairs, all years). Stale = an answer that was right before Y; other = any other answer,",
                "including one that names both the year-Y and a later answer.", "",
                f"| Model | Prompt | {OUT_HEAD} |", "|---|---|" + "---|" * (2 * len(OUTCOMES))] + outc + [
                "", "**Paired tests, all years** (leak a -> b on the same pairs; fixed / broken pairs; exact McNemar p, bold when < 0.05).", "",
                "| Model | Prompt | vs baseline: famous | vs baseline: TAQA | vs strict: famous | vs strict: TAQA |",
                "|---|---|---|---|---|---|"] + tests + [""]


def sft_section(data: Data) -> list[str]:
    L = ["## 2. SFT + replay (Qwen3-4B)", "",
         "One change at a time to the round-3 SFT + replay run (same learning rate, LoRA settings and seeds): no replay questions; the",
         "1,226 TAQA known-only pairs replaced by 1,226 TAQA training pairs drawn at random (49 of them are also known-only pairs);",
         "famous-event pairs only (567); TAQA pairs only (1,226). Mean ± standard deviation (population) over the seeds. Guardrail",
         "changes in points vs the base model on plain questions (vLLM reference, as in round 3); pass counts seeds with TriviaQA and NQ",
         "drops <= 2 points on \"contains\" (in brackets: on exact match too).", "",
         "| Variant | Seeds | " + " | ".join(COLS) + " | Pass |", "|---|---|" + "---|" * (len(COLS) + 1)]
    outc, per_seed = [], []
    base = {ds: pairs(data, f"r3_q4_base_{ds}") for ds in DATA}
    L.append("| base, \"As of\" | - | " + " | ".join(f"{x:.1f}" for x in metrics(base["famous"], base["taqa"])) + " | 0 | 0 | 0 | - |")
    outc.append("| base, \"As of\" | - | " + " | ".join(f"{x:.1f}" for ds in DATA for x in shares(base[ds])) + " |")
    for v, name in SFT.items():
        cols, passes, oc = [[] for _ in COLS], [], []
        for s in SEEDS:
            f, t = pairs(data, sft_run(v, s, "famous")), pairs(data, sft_run(v, s, "taqa"))
            g_run = sft_run(v, s, "guard")
            g = guard_vs(g_run, "r3_q4_plain_guard") if finished(g_run) else None
            if not (f and t and g):
                continue
            oc.append(shares(f) + shares(t))
            for j, x in enumerate(metrics(f, t) + [g["contains"][x] for x in GUARDS]):
                cols[j].append(x)
            passes.append(g["pass"])
            if v != "r3":
                cells = [paired(pairs(data, sft_run("r3", s, ds)), new, part)[0]
                         for ds, new in (("famous", f), ("taqa", t)) for part in ("train", "held-out")]
                per_seed.append(f"| {name} | {s[2:] if s else '0'} | " + " | ".join(cells) + " |")
        n = len(passes)
        if n:
            L.append(f"| {name} | {n} | " + " | ".join(ms(c) for c in cols)
                     + f" | {sum(p != 'no' for p in passes)}/{n} ({sum(p == 'yes' for p in passes)}/{n}) |")
            outc.append(f"| {name} | {n} | " + " | ".join(f"{np.mean(c):.1f}" for c in zip(*oc)) + " |")
    if not per_seed:
        return L[:2] + ["No finished ablation runs yet.", ""]
    return L + ["", "**Answer outcomes** (% of pairs, all years; mean over the seeds).", "",
                f"| Variant | Seeds | {OUT_HEAD} |", "|---|---|" + "---|" * (2 * len(OUTCOMES))] + outc + [
                "", "**Per seed, paired vs round-3 SFT with the same seed** (leak a -> b on the same pairs; fixed / broken pairs; exact",
                "McNemar p, bold when < 0.05).", "",
                "| Variant | Seed | Famous train | Famous held-out | TAQA train | TAQA held-out |", "|---|---|---|---|---|---|"] + per_seed + [""]


def main() -> None:
    data = Data()
    L = ["# Ablations of the two best methods", "",
         "Generated by `scripts/ablation_report.py` from saved runs (`scripts/run_ablation.sh`; configs and training pairs from",
         "`scripts/make_ablation_configs.py`). Answers to the milestone feedback's request for ablations. Rates in %; famous = every",
         "test pair, TAQA = the base model's known pairs; held-out years 2015 and 2020.", ""]
    L += prompt_section(data) + sft_section(data)
    out = R / "lookahead_ablation.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
