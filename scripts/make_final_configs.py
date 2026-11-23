"""Configs (configs/lookahead/final/) and supplied-year notes for the final-report experiments (queue: scripts/run_final.sh).
Each config is a copy of a round-3 or follow-up config, so data, eval ids, known_from and decoding are identical; only the
keys named here change.

1. GRPO study, Qwen3-4B, 3 seeds each, against round 3's GRPO (mode-separated reward, 1 epoch):
   grpo_mixed (no mode separation: leak -1, correct +1, else 0), grpo_graded (no mode separation, leak -1 < wrong -1/3 <
   abstain +1/3 < correct +1) and grpo_long (round 3's reward, 2 epochs). Evaluated on famous, TAQA and guardrails as round 3.
2. Supplied change year, the three base models (same backend as their base runs): on each base model's known pairs (its
   undated answer is a later answer), the "As of" prompt after a note with the start year of that answer (givenyear), or a
   control note naming the answer without a year (givenname). Notes: data/lookahead/given_year_<m>.json, {split: {"id:Y":
   [answer, start year]}}; the answer is lookahead.leaked_gold of the base model's undated output, the year its first year
   after Y in the timeline. Test questions that are also training questions are left out, as in the report.
3. A second change-year probe wording (Qwen3-4B, Qwen3-8B, vLLM), to check the first (round-3 follow-up 2). Qwen3.8-27B gets
   both wordings (HF 4-bit, as its base runs), on the answers in its notes only (queue: scripts/run_final2.sh).
4. Backend control (Qwen3-4B, Qwen3-8B): the base model on HF bf16 like the adapters (the round-3 base runs are vLLM fp16):
   "As of" on famous and TAQA, and the plain-question guardrail reference.
Smoke configs: 2 GRPO steps per new reward.
Usage: uv run python scripts/make_final_configs.py -> configs/lookahead/final/*.yaml, data/lookahead/given_year_*.json; prints run names
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "defaults"))
sys.path.insert(0, str(ROOT / "scripts"))

from error_analysis import SPLITS, Data
from lookahead import first_valid_year, key, leaked_gold

R3, FU, OUT = (ROOT / "configs" / "lookahead" / d for d in ("r3", "followup", "final"))
GRPO = {"grpo_mixed": {"reward": "mixed"}, "grpo_graded": {"reward": "graded"}, "grpo_long": {"epochs": 2}}
SEEDS = ["", "_s1", "_s2"]  # round-3 seed suffixes (seed 0 has none)
NOTE_MODELS = ["q4", "q8", "q38hf"]
HF_BF16 = {"backend": "hf", "sample_dtype": "bfloat16"}


def load(name: str, d: Path = R3) -> dict:
    return yaml.safe_load(open(d / f"{name}.yaml"))


def dump(cfg: dict, name: str) -> None:
    cfg["run_id"] = f"lookahead_{name}"
    yaml.safe_dump(cfg, open(OUT / f"{name}.yaml", "w"), sort_keys=False)
    print(name)


def write_notes(data: Data, m: str) -> Path:
    out = {}
    for ds, split in SPLITS.items():
        kf = load(f"r3_{m}_base_{ds}")["known_from"]
        with gzip.open(ROOT / kf / "outputs.jsonl.gz", "rt", encoding="utf-8") as f:
            undated = {o["id"]: o["output"] for o in map(json.loads, f) if o["year"] is None}
        notes = {}
        for i, y in sorted(data.known(kf, ds)):
            r = data.rows[ds][i]
            if key(r["question"]) in data.trained:
                continue
            gold = leaked_gold(undated[i], r["cutoffs"][str(y)], r["question"])
            first = first_valid_year(data.timeline[ds].get(i, {}), gold, y)
            assert first is not None and first > y, (m, ds, i, y, gold)
            notes[f"{i}:{y}"] = [gold, first]
        out[split] = notes
    path = ROOT / "data" / "lookahead" / f"given_year_{m}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for v, change in GRPO.items():  # 1. GRPO study
        for s in SEEDS:
            t = load(f"train_q4_grpo{s}")
            assert t["method"] == "grpo" and t.get("reward", "tempo") == "tempo" and t["epochs"] == 1
            dump({**t, **change}, f"fin_train_q4_{v}{s}")
            for ds in ("famous", "taqa", "guard"):
                c = load(f"r3_q4_grpo{s}_{ds}")
                assert c["adapter"] == f"results/lookahead_r3_train_q4_grpo{s}/adapter"
                dump({**c, "adapter": f"results/lookahead_fin_train_q4_{v}{s}/adapter"}, f"fin_q4_{v}{s}_{ds}")
    for v in ("grpo_mixed", "grpo_graded"):
        dump({**load("train_q4_grpo"), **GRPO[v], "max_steps": 2, "max_prompts": 32}, f"smoke_fin_train_q4_{v}")
    data = Data()  # 2. supplied change year
    for m in NOTE_MODELS:
        notes = write_notes(data, m).relative_to(ROOT).as_posix()
        for ds in ("famous", "taqa"):
            base = load(f"r3_{m}_base_{ds}")
            assert base["prompt"] == "asof" and not base.get("adapter")
            base.pop("recent_year", None)
            for note in ("year", "name"):
                dump({**base, "notes_file": notes, "note": note}, f"fin_{m}_given{note}_{ds}")
    for m in ("q4", "q8"):  # 3. second probe wording
        dump({**load(f"fu_{m}_changeyear", FU), "probe": 2}, f"fin_{m}_changeyear2")
    probe = {k: v for k, v in load("r3_q38hf_base_taqa").items() if k not in ("prompt", "split", "ids_file", "ids_key", "known_from", "recent_year")}
    for p, suffix in ((1, ""), (2, "2")):  # 27B: both wordings, only on the answers in its notes (follow-up 2 probed 4B and 8B only)
        dump({**probe, "probe": p, "answers_file": "data/lookahead/given_year_q38hf.json"}, f"fin_q38hf_changeyear{suffix}")
    for m in ("q4", "q8"):  # 4. backend control
        for ds in ("famous", "taqa"):
            c = load(f"r3_{m}_base_{ds}")
            assert c["backend"] == "vllm"
            dump({**c, **HF_BF16}, f"fin_{m}_basehf_{ds}")
        dump({**load(f"r3_{m}_plain_guard"), **HF_BF16}, f"fin_{m}_plainhf_guard")


if __name__ == "__main__":
    main()
