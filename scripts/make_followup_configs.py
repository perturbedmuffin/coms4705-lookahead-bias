"""Configs for the final-report follow-ups (Phase 2), kept apart from the round-3 grid (configs/lookahead/followup/).

1. strict + adapter: every trained 4B/8B adapter (SFT, DPO, GRPO; all seeds) evaluated with the strict prompt instead of "As of"
   (famous, TAQA with the recent-date control, guardrails with the strict prompt). Copied from the round-3 configs, so data,
   eval ids and known_from are identical; only the prompt and run_id change.
Usage: uv run python scripts/make_followup_configs.py -> configs/lookahead/followup/*.yaml, prints run names
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
R3 = ROOT / "configs" / "lookahead" / "r3"
OUT = ROOT / "configs" / "lookahead" / "followup"
ADAPTERS = {"q4": ["sft", "dpo", "grpo"], "q8": ["sft", "dpo"]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for m, meths in ADAPTERS.items():
        for meth in meths:
            for s in ("", "_s1", "_s2"):
                for ds in ("famous", "taqa", "guard"):
                    cfg = yaml.safe_load(open(R3 / f"r3_{m}_{meth}{s}_{ds}.yaml"))
                    assert cfg.get("adapter"), (m, meth, s, ds)
                    name = f"fu_{m}_{meth}{s}_strict_{ds}"
                    cfg["run_id"] = f"lookahead_{name}"
                    if ds == "guard":
                        cfg["guard_prompt"] = "strict"
                    else:
                        assert cfg["prompt"] == "asof"
                        cfg["prompt"] = "strict"
                    yaml.safe_dump(cfg, open(OUT / f"{name}.yaml", "w"), sort_keys=False)
                    print(name)


if __name__ == "__main__":
    main()
