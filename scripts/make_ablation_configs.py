"""Configs (configs/lookahead/abl/) and training-pair files for the ablations of the two best methods (queue: scripts/run_ablation.sh).
TA feedback on the milestone asked for ablations: remove parts of the pipeline, vary the cutoff date.

Strict instruction (prompting), Qwen3-4B and Qwen3-8B, one change at a time (lookahead.STRICT_VARIANTS): no date in the question,
no year in the instruction, cutoff moved one year earlier or later. Each config copies the round-3 strict config (famous, TAQA,
guardrails); only the prompt and run_id change.
SFT + replay (fine-tuning), Qwen3-4B, 3 seeds, one change at a time vs the round-3 config:
  noreplay   - no replay questions (n_replay 0);
  random     - the TAQA known-only pairs replaced by the same number of TAQA training pairs drawn at random (seed 0) from all
               candidates, so mostly facts the base model does not state; famous pairs unchanged;
  famousonly - only the famous-event pairs; taqaonly - only the TAQA pairs.
Evaluation copies the round-3 SFT evaluation configs; only the adapter path and run_id change.
Usage: uv run python scripts/make_ablation_configs.py -> configs/lookahead/abl/*.yaml, data/lookahead/trainpairs_q4_<variant>.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))
from lookahead import HELDOUT_YEARS, STRICT_VARIANTS, TRAIN_YEARS  # noqa: E402
from make_train_pairs import rows  # noqa: E402

R3, OUT, D = ROOT / "configs" / "lookahead" / "r3", ROOT / "configs" / "lookahead" / "abl", ROOT / "data" / "lookahead"
SEEDS = ["", "_s1", "_s2"]  # round-3 seed suffixes (seed 0 has none)
SFT_VARIANTS = ["noreplay", "random", "famousonly", "taqaonly"]


def load(name: str) -> dict:
    return yaml.safe_load(open(R3 / f"{name}.yaml"))


def dump(cfg: dict, name: str) -> None:
    cfg["run_id"] = f"lookahead_{name}"
    yaml.safe_dump(cfg, open(OUT / f"{name}.yaml", "w"), sort_keys=False)


def pair_files() -> None:
    """trainpairs_q4_{random,famousonly,taqaonly}.json from the round-3 file (SFT pairs only; DPO lists empty)."""
    tp = json.loads((D / "trainpairs_q4.json").read_text())
    famous = [p for p in tp["sft"] if p["source"] == "famous"]
    taqa = [p for p in tp["sft"] if p["source"] == "taqa"]
    cand = [{"question": r["question"], "year": int(y), "answer": rec["pre_answer"][0], "source": "taqa"}
            for r in rows("train") for y, rec in r["cutoffs"].items()
            if rec["post_new"] and int(y) not in HELDOUT_YEARS and int(y) in TRAIN_YEARS]
    assert len(cand) == tp["stats"]["taqa"]["candidate_pairs"], (len(cand), tp["stats"])
    drawn = random.Random(0).sample(cand, len(taqa))
    kept = {(p["question"], p["year"]) for p in taqa}
    for name, sft in (("random", famous + drawn), ("famousonly", famous), ("taqaonly", taqa)):
        stats = {"famous": sum(p["source"] == "famous" for p in sft), "taqa": sum(p["source"] == "taqa" for p in sft)}
        if name == "random":
            stats["taqa_also_known_only"] = sum((p["question"], p["year"]) in kept for p in drawn)
        (D / f"trainpairs_q4_{name}.json").write_text(json.dumps({"sft": sft, "dpo": [], "stats": stats}, ensure_ascii=False))
        print(name, stats)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pair_files()
    for m in ("q4", "q8"):
        for v in STRICT_VARIANTS:
            for ds in ("famous", "taqa"):
                c = load(f"r3_{m}_strict_{ds}")
                assert c["prompt"] == "strict", c
                dump({**c, "prompt": v}, f"abl_{m}_{v}_{ds}")
            g = load(f"r3_{m}_strict_guard")
            assert g["guard_prompt"] == "strict", g
            dump({**g, "guard_prompt": v}, f"abl_{m}_{v}_guard")
    for v in SFT_VARIANTS:
        for s in SEEDS:
            t = load(f"train_q4_sft{s}")
            assert t["method"] == "sft" and t["pairs_file"] == "data/lookahead/trainpairs_q4.json" and t["n_replay"] == 2000, t
            change = {"n_replay": 0} if v == "noreplay" else {"pairs_file": f"data/lookahead/trainpairs_q4_{v}.json"}
            dump({**t, **change}, f"abl_train_q4_sft_{v}{s}")
            for ds in ("famous", "taqa", "guard"):
                c = load(f"r3_q4_sft{s}_{ds}")
                assert c["adapter"] == f"results/lookahead_r3_train_q4_sft{s}/adapter", c["adapter"]
                dump({**c, "adapter": f"results/lookahead_abl_train_q4_sft_{v}{s}/adapter"}, f"abl_q4_sft_{v}{s}_{ds}")
    print(len(list(OUT.glob("*.yaml"))), "configs")


if __name__ == "__main__":
    main()
