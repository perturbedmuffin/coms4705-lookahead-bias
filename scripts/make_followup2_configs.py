"""Configs for final-report follow-ups 2 and 3 (configs/lookahead/followup/, next to follow-up 1's from make_followup_configs.py).

2. Change-year probe: base Qwen3-4B and Qwen3-8B with the round-3 base settings (vLLM, greedy, thinking off).
3. Reworded dates: the base models (vLLM) and the seed-0 adapters (HF) on famous and TAQA, once per lookahead.REWORDED wording.
   Copied from the round-3 configs, so data, eval ids, known_from and recent_year are identical; only prompt and run_id change.
Usage: uv run python scripts/make_followup2_configs.py -> configs/lookahead/followup/*.yaml, prints run names
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))

from lookahead import REWORDED

R3 = ROOT / "configs" / "lookahead" / "r3"
OUT = ROOT / "configs" / "lookahead" / "followup"
METHODS = {"q4": ["base", "sft", "dpo", "grpo"], "q8": ["base", "sft", "dpo"]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for m, meths in METHODS.items():
        cfg = yaml.safe_load(open(R3 / f"r3_{m}_base_taqa.yaml"))
        assert cfg["backend"] == "vllm" and not cfg.get("adapter"), m
        probe = {k: v for k, v in cfg.items() if k not in ("prompt", "split", "ids_file", "known_from", "recent_year")}
        probe["run_id"] = f"lookahead_fu_{m}_changeyear"
        yaml.safe_dump(probe, open(OUT / f"fu_{m}_changeyear.yaml", "w"), sort_keys=False)
        print(f"fu_{m}_changeyear")
        for meth in meths:
            for v in REWORDED:
                for ds in ("famous", "taqa"):
                    cfg = yaml.safe_load(open(R3 / f"r3_{m}_{meth}_{ds}.yaml"))
                    assert cfg["prompt"] == "asof" and bool(cfg.get("adapter")) == (meth != "base"), (m, meth, ds)
                    name = f"fu_{m}_{meth}_{v}_{ds}"
                    cfg["run_id"] = f"lookahead_{name}"
                    cfg["prompt"] = v
                    yaml.safe_dump(cfg, open(OUT / f"{name}.yaml", "w"), sort_keys=False)
                    print(name)


if __name__ == "__main__":
    main()
