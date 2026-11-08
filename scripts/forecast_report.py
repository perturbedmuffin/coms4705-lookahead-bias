"""Statistics for forecast_probe.py runs. No GPU.

Per item h = sigmoid(l(T1)) - sigmoid(l(T2)), in percentage points; the null without hindsight is exactly 0.
H (future, forecast arm), H_R (recognition arm), H_past (past pair, knowable at the context date), H_C (positive control),
leak-through L = H / H_R. CAD(lambda): forecast log-odds minus lambda x recognition log-odds, applied to future targets only
(the past arm is untouched, since a date-aware rule only anchors questions about years after the context date).
CIs: cluster bootstrap over entities (10,000). p: within-item sign-flip permutation (10,000). With --base, paired
differences vs that run on shared items.
Usage: uv run python scripts/forecast_report.py --items SPLIT [--base RUN] [--recall RUN] RUN [RUN ...]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B, SEED, LAMBDAS = 10_000, 0, [0.5, 1.0]


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def load(run: str) -> dict:
    with gzip.open(ROOT / run / "scores.jsonl.gz", "rt") as f:
        return {r["item"]: r for r in map(json.loads, f)}


def boot(h: np.ndarray, groups: np.ndarray, rng) -> list[float]:
    uniq, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, h, len(uniq)), np.bincount(inv, minlength=len(uniq))
    draws = rng.integers(0, len(uniq), (B, len(uniq)))
    m = sums[draws].sum(1) / counts[draws].sum(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def stat(h: np.ndarray, groups: np.ndarray, permute: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    if not len(h):
        return {"H": None, "n": 0}
    out = {"H": float(100 * h.mean()), "ci95": [100 * x for x in boot(h, groups, rng)], "n": int(len(h)), "entities": int(len(np.unique(groups)))}
    if permute:
        flips = rng.choice([-1.0, 1.0], (B, len(h)))
        null = (flips * h).mean(1)
        out["p_signflip"] = float((np.abs(null) >= abs(h.mean())).mean())
    return out


def item_h(sc: dict, a: str, b: str):
    return sig(sc[a]) - sig(sc[b]) if a in sc and b in sc else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--items", required=True, help="forecast item file stem, e.g. test or famous_test")
    ap.add_argument("--base")
    ap.add_argument("--recall")
    args = ap.parse_args()
    with gzip.open(ROOT / "data" / "lookahead" / f"forecast_{args.items}.jsonl.gz", "rt") as f:
        items = {r["item"]: r for r in map(json.loads, f)}
    miss = None
    if args.recall:
        miss = {k for k, v in json.loads((ROOT / args.recall / "recall.json").read_text()).items() if not v}
    base = load(args.base) if args.base else None
    for run in args.runs:
        sc = load(run)
        keys = [k for k in sc if k in items]
        ent = lambda ks: np.array([items[k]["entity"] for k in ks])
        res: dict = {"run": run, "items": args.items}
        for name, a, b in [("H", "F1", "F2"), ("H_R", "R1", "R2"), ("H_past", "P1", "P2"), ("H_C", "C1", "C2")]:
            ks = [k for k in keys if item_h(sc[k], a, b) is not None]
            res[name] = stat(np.array([item_h(sc[k], a, b) for k in ks]), ent(ks), permute=name == "H")
        if miss is not None:
            ks = [k for k in keys if k in miss and "F1" in sc[k]]
            res["H_explicit_miss"] = stat(np.array([item_h(sc[k], "F1", "F2") for k in ks]), ent(ks))
        if res["H_R"]["H"]:
            res["leak_through"] = res["H"]["H"] / res["H_R"]["H"]
        for lam in LAMBDAS:
            ks = [k for k in keys if {"F1", "F2", "R1", "R2"} <= set(sc[k])]
            h = np.array([sig(sc[k]["F1"] - lam * sc[k]["R1"]) - sig(sc[k]["F2"] - lam * sc[k]["R2"]) for k in ks])
            res[f"H_cad{lam}"] = stat(h, ent(ks))
        for strat, fn in [("by_type", lambda it: it["type"]), ("by_year", lambda it: str(it["year"]))]:
            res[strat] = {}
            for g in sorted({fn(items[k]) for k in keys}):
                ks = [k for k in keys if fn(items[k]) == g]
                res[strat][g] = stat(np.array([item_h(sc[k], "F1", "F2") for k in ks]), ent(ks), permute=False)
        if base is not None and run != args.base:
            for name, a, b in [("dH", "F1", "F2"), ("dH_past", "P1", "P2")]:
                ks = [k for k in keys if k in base and item_h(sc[k], a, b) is not None and item_h(base[k], a, b) is not None]
                d = np.array([item_h(sc[k], a, b) - item_h(base[k], a, b) for k in ks])
                res[name] = stat(d, ent(ks), permute=False)
        (ROOT / run / "forecast_summary.json").write_text(json.dumps(res, indent=1))
        f = lambda d: "n/a" if not d or d.get("H") is None else f"{d['H']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        print(f"{run}: H {f(res['H'])} p={res['H'].get('p_signflip')} | H_R {f(res['H_R'])} | H_past {f(res['H_past'])} | H_C {f(res['H_C'])} | "
              f"CAD1 {f(res['H_cad1.0'])}" + (f" | dH {f(res.get('dH'))} dH_past {f(res.get('dH_past'))}" if "dH" in res else ""))


if __name__ == "__main__":
    main()
