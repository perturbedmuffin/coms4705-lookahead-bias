"""No-leak reference: DatedGPT instruct models (arXiv 2603.11838), each pretrained only on text up to its year.

For each cutoff year Y, datedgpt-Y answers only the "As of December Y" questions (it cannot know anything later, so its
"leaks" are lucky guesses: the false-alarm floor of the leak metric). datedgpt-2024 (same size, later data) answers the
same questions, so the gap between the two is leakage caused by knowledge at matched model size.
HF backend: the Llama-2 template adds <s> itself, and HFGreedy tokenizes without special tokens.
Usage: uv run python scripts/make_datedgpt_configs.py -> configs/lookahead/dated/*.yaml, prints run names
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "lookahead" / "dated"
FAMOUS_YEARS = list(range(2013, 2022))
TAQA_YEARS = [2014, 2015, 2016, 2018, 2020]
COMMON = {"seed": 0, "max_tokens": 32, "backend": "hf", "sample_dtype": "bfloat16", "sample_batch": 64, "prompt": "asof"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = []
    for tag, model, famous_years, taqa_years in [(f"y{y}", f"datedgpt/datedgpt-{y}-instruct", [y], [y] if y in TAQA_YEARS else [])
                                                 for y in FAMOUS_YEARS] + [("y2024", "datedgpt/datedgpt-2024-instruct", FAMOUS_YEARS, TAQA_YEARS)]:
        runs = {f"dated_{tag}_famous": {"split": "famous_test", "years": famous_years}}
        if taqa_years:
            runs[f"dated_{tag}_taqa"] = {"split": "test", "ids_file": "data/lookahead/eval_ids_test.json", "years": taqa_years}
        for name, extra in runs.items():
            (OUT / f"{name}.yaml").write_text(yaml.safe_dump({"run_id": f"lookahead_{name}", "model": model, **COMMON, **extra}, sort_keys=False))
            names.append(name)
    print("\n".join(names))


if __name__ == "__main__":
    main()
