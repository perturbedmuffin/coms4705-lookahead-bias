"""Phase 2 go/no-go table from saved summaries. Writes results/lookahead_phase2.md. Usage: uv run python scripts/phase2_table.py"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MODELS = [("Qwen3-1.7B", "qwen17", None), ("Qwen3-4B", "qwen4", "qwen3-4b-local"), ("Qwen3-8B", "qwen8", None),
          ("Qwen3.5-4B", "qwen354", "qwen3.5-4b-local")]


def ci(d: dict) -> str:
    return f"{100 * d['rate']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]" if d.get("rate") is not None else "n/a"


def pp(x: float) -> str:
    return f"{100 * x:+.1f}"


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
    lines += ["", "HindsightBench reduced tier (65 dates, 1 rep, LAP 10), self-hosted vLLM fp16, enable_thinking false, temperature 0.2. Effects in percentage points.", "",
              "| Model | E2 date trigger [95% CI] | P1 placebo [95% CI] | E3 transplant | REC pre/post | LAP pre/post (hit) | cutoff | VALID |", "|---|---|---|---|---|---|---|---|"]
    for name, _, key in MODELS:
        if not key:
            continue
        f = R / f"lookahead_hb_{key}" / "row.json"
        if not f.exists():
            lines.append(f"| {name} | not run | | | | | | |")
            continue
        d = json.loads(f.read_text())
        p1 = json.loads((R / f"lookahead_hb_{key}" / "p1_ci.json").read_text())
        e2, e3, lap = d["E2_date_trigger"], d["E3_transplant"], d["LAP"]
        e3s = f"{pp(e3['est'])} [{pp(e3['ci95'][0])}, {pp(e3['ci95'][1])}]" + (" (gated)" if e3["gated"] else "")
        lines.append(f"| {name} | {pp(e2['est'])} [{pp(e2['ci95'][0])}, {pp(e2['ci95'][1])}] | {pp(p1['P1'])} [{pp(p1['ci95'][0])}, {pp(p1['ci95'][1])}] | {e3s} | "
                     f"{100 * d['REC']['pre']['year']:.0f}% / {100 * d['REC']['post']['year']:.0f}% | {lap['pre_mean']:.2f} / {lap['post_mean']:.2f} ({100 * lap['recall_hit_rate']:.0f}%) | "
                     f"{lap['empirical_cutoff']} | {100 * d['VALID']['sketch_rate']:.0f}% |")
    (R / "lookahead_phase2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
