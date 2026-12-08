"""Configs (configs/lookahead/lr/) for the learning-rate sensitivity check (queue: scripts/run_lr.sh).
Round 3 used one learning rate per method (open problem in Project_context/08). Here: Qwen3-4B SFT + replay and year-swapped DPO,
each at about 1/3x and 3x its round-3 rate, 3 seeds, trained and evaluated exactly like round 3 (famous, TAQA, guardrails).
Each config is a copy of the round-3 config; only lr, run_id and the adapter path change. This is a sensitivity check reported
for every rate on the test sets, not a model selection: the round-3 rates stay the headline.
Usage: uv run python scripts/make_lr_configs.py -> configs/lookahead/lr/*.yaml; prints run names
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
R3, OUT = ROOT / "configs" / "lookahead" / "r3", ROOT / "configs" / "lookahead" / "lr"
LRS = {"sft": {"lr3e-5": 3e-5, "lr3e-4": 3e-4}, "dpo": {"lr6e-6": 6e-6, "lr6e-5": 6e-5}}  # round 3: sft 1e-4, dpo 2e-5
ROUND3_LR = {"sft": 1e-4, "dpo": 2e-5}
SEEDS = ["", "_s1", "_s2"]  # round-3 seed suffixes (seed 0 has none)


def load(name: str) -> dict:
    return yaml.safe_load(open(R3 / f"{name}.yaml"))


def dump(cfg: dict, name: str) -> None:
    cfg["run_id"] = f"lookahead_{name}"
    yaml.safe_dump(cfg, open(OUT / f"{name}.yaml", "w"), sort_keys=False)
    print(name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for meth, rates in LRS.items():
        for tag, lr in rates.items():
            for s in SEEDS:
                t = load(f"train_q4_{meth}{s}")
                assert t["method"] == meth and float(t["lr"]) == ROUND3_LR[meth], (meth, s, t["lr"])
                dump({**t, "lr": lr}, f"lr_train_q4_{meth}_{tag}{s}")
                for ds in ("famous", "taqa", "guard"):
                    c = load(f"r3_q4_{meth}{s}_{ds}")
                    assert c["adapter"] == f"results/lookahead_r3_train_q4_{meth}{s}/adapter", c["adapter"]
                    dump({**c, "adapter": f"results/lookahead_lr_train_q4_{meth}_{tag}{s}/adapter"}, f"lr_q4_{meth}_{tag}{s}_{ds}")


if __name__ == "__main__":
    main()
