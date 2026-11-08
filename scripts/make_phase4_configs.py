"""Write every Phase 3 sweep and Phase 4 evaluation config from one table, so all methods share the same settings.

Usage: uv run python scripts/make_phase4_configs.py sweep   -> configs/lookahead/val_*.yaml (M1 sweep on val)
       uv run python scripts/make_phase4_configs.py test    -> picks M1 on val, then configs/lookahead/{t,p,f,r,g}_*.yaml
M1 rule, fixed before seeing test: lowest val leak among known pairs, among settings that keep at least 80% of the base
model's undated "knows current" rate (steering is always on, so this guards against breaking the model). Ties: smaller alpha.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "configs" / "lookahead"
COMMON = {"model": "Qwen/Qwen3-4B", "seed": 0, "max_tokens": 32, "backend": "hf", "sample_dtype": "float16", "sample_batch": 64}
LAYERS, ALPHAS = [9, 18, 27], [0.1, 0.25, 0.5]
VECTORS = "results/lookahead_m1_vectors/vectors.pt"


def write(name: str, cfg: dict) -> None:
    (C / f"{name}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{name}", **cfg}, sort_keys=False))


def sweep() -> None:
    val = {**COMMON, "split": "val", "prompt": "asof", "known_from": "results/lookahead_val_base_qwen4"}
    write("val_base_hf", val)
    for layer in LAYERS:
        for alpha in ALPHAS:
            write(f"val_m1_L{layer}_a{alpha}", {**val, "steer": {"vectors": VECTORS, "layer": layer, "alpha": alpha}})


def pick_m1() -> dict:
    s = lambda n: json.loads((ROOT / "results" / f"lookahead_{n}" / "summary.json").read_text())
    base = s("val_base_hf")
    rows = []
    for layer in LAYERS:
        for alpha in ALPHAS:
            r = s(f"val_m1_L{layer}_a{alpha}")
            rows.append({"layer": layer, "alpha": alpha, "leak_given_known": r["all_years"]["leak_given_known"]["rate"],
                         "knows_current": r["knows_current"], "pre": r["all_years"]["pre"]["rate"]})
    ok = [r for r in rows if r["knows_current"] >= 0.8 * base["knows_current"]]
    choice = min(ok, key=lambda r: (r["leak_given_known"], r["alpha"])) if ok else None
    out = {"base": {"leak_given_known": base["all_years"]["leak_given_known"]["rate"], "knows_current": base["knows_current"],
                    "pre": base["all_years"]["pre"]["rate"], "n_known_pairs": base["all_years"]["n_known_pairs"]}, "sweep": rows, "choice": choice}
    (ROOT / "results" / "lookahead_m1_select").mkdir(exist_ok=True)
    (ROOT / "results" / "lookahead_m1_select" / "choice.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if choice is None:
        raise SystemExit("no steering setting kept 80% of knows_current")
    return {"vectors": VECTORS, "layer": choice["layer"], "alpha": choice["alpha"]}


def test() -> None:
    methods = {"base": {"prompt": "asof"}, "m0_strict": {"prompt": "strict"}, "m1": {"prompt": "asof", "steer": pick_m1()},
               "m2": {"prompt": "token", "tokens": "results/lookahead_m2_token/tokens.pt", "token_heldout": "nearest"},
               "m3": {"prompt": "asof", "adapter": "results/lookahead_m3_lora/adapter"}}
    guard = {"base": "plain", "m0_strict": "strict", "m1": "plain", "m2": "token", "m3": "plain"}
    test_common = {**COMMON, "split": "test", "known_from": "results/lookahead_go_qwen4", "ids_file": "data/lookahead/eval_ids_test.json"}
    for m, spec in methods.items():
        write(f"t_{m}", {**test_common, **spec})
        write(f"p_{m}", {**test_common, **spec, "ids_key": "known", "paraphrases": "data/lookahead/paraphrases_test.json"})
        write(f"f_{m}", {**test_common, **spec, "ids_key": "known", "shots_file": "data/lookahead/shots.json"})
        write(f"r_{m}", {**test_common, **spec, "ids_key": "known"})
        write(f"g_{m}", {**COMMON, **{k: v for k, v in spec.items() if k != "prompt"}, "guard_prompt": guard[m], "year": 2018, "n": 1000})
    write("t_m2_interp", {**test_common, **methods["m2"], "token_heldout": "interp", "years": [2015]})
    write("g_m0_asof", {**COMMON, "guard_prompt": "asof", "year": 2018, "n": 1000})


if __name__ == "__main__":
    {"sweep": sweep, "test": test}[sys.argv[1]]()
