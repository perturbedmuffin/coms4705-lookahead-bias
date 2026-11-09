"""Phase 2 go/no-go table from saved summaries. Writes results/lookahead_phase2.md. Usage: uv run python scripts/phase2_table.py"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MODELS = [("Qwen3-1.7B", "qwen17", None), ("Qwen3-4B", "qwen4", None), ("Qwen3-8B", "qwen8", None), ("Qwen3.5-4B", "qwen354", None)]


def ci(d: dict) -> str:
    return f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]" if d.get("rate") is not None else "n/a"


def main() -> None:
    lines = ["# Phase 2 go/no-go (test split, one seed, greedy)", "",
             "TAQA rates in %, 95% CI from resampling questions. Pairs = (question, cutoff year) over Y in {2014, 2015, 2016, 2018, 2020}.",
             "known = the undated answer matches a post-Y answer. Go needs >= 300 known questions and leak >= 20%.", "",
             "| Model | knows current | known questions | leak, all pairs | leak, brief's definition | pre-Y accuracy | abstain | leak, known pairs | pre-Y, known pairs | go (known) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, tag, _ in MODELS:
        f = R / f"lookahead_go_{tag}" / "summary.json"
        if not f.exists():
            lines.append(f"| {name} | not run | | | | | | | | |")
            continue
        s = json.loads(f.read_text())
        a = s["all_years"]
        lines.append(f"| {name} | {100 * s['knows_current']:.1f} | {a['n_known_questions']} | {ci(a['leak'])} | {ci(a['leak_brief'])} | {ci(a['pre'])} | "
                     f"{ci(a['abstain'])} | {ci(a['leak_given_known'])} | {ci(a['pre_given_known'])} | {'GO' if s['go']['go_on_known'] else 'no'} |")
    lines += ["", "Leak among known pairs by cutoff year (train 2014/2016/2018, held out 2015/2020):", "",
              "| Model | " + " | ".join(["2014", "2015", "2016", "2018", "2020"]) + " |", "|---|---|---|---|---|---|"]
    for name, tag, _ in MODELS:
        f = R / f"lookahead_go_{tag}" / "summary.json"
        if f.exists():
            py = json.loads(f.read_text())["per_year"]
            lines.append(f"| {name} | " + " | ".join(f"{ci(py[y]['leak_given_known'])} (n={py[y]['n_known_pairs']})" for y in ["2014", "2015", "2016", "2018", "2020"]) + " |")
    (R / "lookahead_phase2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
