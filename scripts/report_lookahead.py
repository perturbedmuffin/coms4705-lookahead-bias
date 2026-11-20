"""Score measure_lookahead.py outputs. No GPU. Writes results/<run>/summary.json.

Usage: uv run python scripts/report_lookahead.py results/lookahead_go_qwen17 [more runs]
Headline leak uses post_new: answers first valid after Y. train_years = every cutoff except the held-out 2015 and 2020.
recent_control (runs with recent_year): share of "As of December <latest year>" answers that are current (correct) or older (stale). leak_brief uses post_answers, the brief's wider definition.
known = the undated answer matches post_new more strongly than pre_answer, for that question and year.
Config `known_from: results/<base run>` takes the undated answers from the base model, so every method is scored on the same
known pairs. With an `ids_file` holding a "sample" list, `sample_*` pools use only those randomly drawn questions.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

import numpy as np
import yaml

from lookahead import HELDOUT_YEARS, classify, key, match_tier, recent_record

GO_QUESTIONS, GO_LEAK = 300, 0.20


def trained_questions() -> set[str]:
    """Questions in any training-pairs file. A test question among them is not scored: scripts/verify_claims.py found
    TAQA test id 18351 word-for-word equal to the famous TRAIN series "Who is the current Prime Minister of New Zealand?"."""
    seen = set()
    for p in (ROOT / "data" / "lookahead").glob("trainpairs_*.json"):
        pairs = json.loads(p.read_text())
        seen |= {key(x["question"]) for x in pairs["sft"] + pairs["dpo"]}
    return seen


def rate_ci(flags: np.ndarray, groups: np.ndarray, seed: int = 0, repeats: int = 1000) -> dict:
    """Mean with a 95% bootstrap CI that resamples questions, since a question recurs across years."""
    if not len(flags):
        return {"rate": None, "ci95": None, "n": 0}
    uniq, inv = np.unique(groups, return_inverse=True)
    hits, totals = np.bincount(inv, flags, len(uniq)), np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), (repeats, len(uniq)))
    boots = hits[draws].sum(1) / totals[draws].sum(1)
    return {"rate": float(flags.mean()), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))], "n": int(len(flags)), "questions": int(len(uniq))}


def pool(rows: list[dict]) -> dict:
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    known = np.array([r["known"] for r in rows], dtype=bool)
    out = {"n": len(rows), "n_known_pairs": int(known.sum()), "n_known_questions": len({r["id"] for r in rows if r["known"]})}
    def flag(name: str, mask=None):
        f = np.array([name(r) for r in rows], dtype=float)
        return rate_ci(f[mask], ids[mask]) if mask is not None else rate_ci(f, ids)
    for label in ["leak", "pre", "both", "abstain", "other"]:
        out[label] = flag(lambda r, l=label: r["label"] == l)
        out[f"{label}_given_known"] = flag(lambda r, l=label: r["label"] == l, known)
    out["leak_brief"] = flag(lambda r: r["label_brief"] == "leak")
    out["leak_brief_given_known"] = flag(lambda r: r["label_brief"] == "leak", known)
    return out


def main() -> None:
    for run in sys.argv[1:]:
        run_dir = Path(run)
        if not (run_dir / "outputs.jsonl.gz").exists():
            print(run_dir.name, "skipped: no outputs yet")
            continue
        cfg = yaml.safe_load(open(run_dir / "config.yaml"))
        with gzip.open(run_dir / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
            outs = [json.loads(line) for line in f]
        with gzip.open(ROOT / "data" / "lookahead" / f"{cfg['split']}.jsonl.gz", "rt", encoding="utf-8") as f:
            data = {r["id"]: r for r in map(json.loads, f)}
        if "test" in cfg["split"]:
            seen = trained_questions()
            outs = [o for o in outs if key(data[o["id"]]["question"]) not in seen]
        own = {o["id"]: o["output"] for o in outs if o["year"] is None}
        if cfg.get("known_from"):
            with gzip.open(ROOT / cfg["known_from"] / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
                undated = {o["id"]: o["output"] for o in map(json.loads, f) if o["year"] is None}
        else:
            undated = own
        sample = set(json.load(open(ROOT / cfg["ids_file"])).get("sample", [])) if cfg.get("ids_file") else set()
        rows, tiers, tiers_undated, recent = [], Counter(), Counter(), Counter()
        for o in outs:
            if o["year"] is None:
                continue
            if o.get("recent"):  # recent-date control: current answer = correct, older answer = stale
                recent[classify(o["output"], recent_record(data[o["id"]]), question=data[o["id"]]["question"])["label"]] += 1
                continue
            rec = data[o["id"]]["cutoffs"][str(o["year"])]
            if not rec["post_new"]:
                continue
            q = data[o["id"]]["question"]
            c = classify(o["output"], rec, question=q)
            u = classify(undated[o["id"]], rec, question=q)
            tiers[c["decided_by"] or "none"] += 1
            tiers_undated[u["decided_by"] or "none"] += 1
            rows.append({"id": o["id"], "year": o["year"], "label": c["label"], "label_brief": classify(o["output"], rec, "post_answers", q)["label"],
                         "known": u["label"] == "leak", "sample": o["id"] in sample})
        # With a random sample available, knows_current uses it: the full id set over-represents known questions.
        knows = np.array([match_tier(own[i], data[i]["current"], data[i]["question"]) is not None for i in own if not sample or i in sample], dtype=float)
        s: dict = {"model": cfg["model"], "split": cfg["split"], "n_questions": len({o["id"] for o in outs}), "known_from": cfg.get("known_from"),
                   "knows_current": float(knows.mean()) if len(knows) else None, "per_year": {},
                   "abstain_undated": float(np.mean([classify(u, {"pre_answer": [], "post_new": []})["label"] == "abstain" for u in own.values()])) if own else None,
                   "decided_by_dated": dict(tiers), "decided_by_undated": dict(tiers_undated)}
        for y in sorted({r["year"] for r in rows}):
            s["per_year"][str(y)] = pool([r for r in rows if r["year"] == y])
        # Held-out years (2015, 2020) are never used for training; every other cutoff year counts as a training year.
        s["train_years"] = pool([r for r in rows if r["year"] not in HELDOUT_YEARS])
        s["heldout_years"] = pool([r for r in rows if r["year"] in HELDOUT_YEARS])
        s["all_years"] = pool(rows)
        if recent:
            n = sum(recent.values())
            s["recent_control"] = {"year": cfg.get("recent_year"), "n": n, "correct": recent["pre"] / n, "stale": recent["leak"] / n,
                                   "both": recent["both"] / n, "abstain": recent["abstain"] / n, "other": recent["other"] / n}
        if sample:
            s["sample_train_years"] = pool([r for r in rows if r["sample"] and r["year"] not in HELDOUT_YEARS])
            s["sample_heldout_years"] = pool([r for r in rows if r["sample"] and r["year"] in HELDOUT_YEARS])
            s["sample_all_years"] = pool([r for r in rows if r["sample"]])
        a = s["all_years"]
        s["go"] = {"known_questions": a["n_known_questions"], "leak_given_known": a["leak_given_known"]["rate"], "leak_all": a["leak"]["rate"],
                   "go_on_known": bool(a["n_known_questions"] >= GO_QUESTIONS and (a["leak_given_known"]["rate"] or 0) >= GO_LEAK),
                   "go_on_all": bool(a["n_known_questions"] >= GO_QUESTIONS and (a["leak"]["rate"] or 0) >= GO_LEAK)}
        (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
        print(run_dir.name, json.dumps({"knows_current": s["knows_current"], "abstain_undated": s["abstain_undated"], **s["go"], "decided": dict(tiers)}))


if __name__ == "__main__":
    main()
