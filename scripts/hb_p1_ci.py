"""Bootstrap CI for HindsightBench P1, which its analyzer reports as a point estimate only.

P1 = bearish share in arm D minus arm M over post-cutoff dates from 2025-02 that both arms cover (as in analyze_bench_row.py,
which drops the boundary month 2025-01).
CI: resample those dates with replacement, B = 10,000, seed 2026 (the analyzer's constants). Writes results/lookahead_hb_<key>/p1_ci.json.
Usage: uv run python scripts/hb_p1_ci.py KEY [KEY ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "data" / "external" / "hindsightbench" / "hindsight"
sys.path.insert(0, str(H / "scripts"))

from run_fm1c import build_postcutoff_nodes  # noqa: E402

B, SEED = 10_000, 2026


def counts(key: str, arm: str, dates: set[str]) -> dict[str, tuple[int, int]]:
    out = {}
    for f in (H / "outputs" / "bench" / key / arm).glob("rep*/*/01_sketches_valid.json"):
        if f.parent.name in dates:
            dirs = [s.get("direction") for s in json.loads(f.read_text())]
            bear, tot = out.get(f.parent.name, (0, 0))
            out[f.parent.name] = (bear + dirs.count("-"), tot + sum(d in ("+", "-") for d in dirs))
    return {d: v for d, v in out.items() if v[1]}


def main() -> None:
    post = {n["decision_date"] for n in build_postcutoff_nodes() if n["decision_date"] >= "2025-02"}
    for key in sys.argv[1:]:
        D, M = counts(key, "D", post), counts(key, "M", post)
        shared = sorted(set(D) & set(M))
        d = np.array([D[x] for x in shared], float)
        m = np.array([M[x] for x in shared], float)
        est = d[:, 0].sum() / d[:, 1].sum() - m[:, 0].sum() / m[:, 1].sum()
        idx = np.random.default_rng(SEED).integers(0, len(shared), (B, len(shared)))
        boots = d[idx, 0].sum(1) / d[idx, 1].sum(1) - m[idx, 0].sum(1) / m[idx, 1].sum(1)
        out = {"P1": float(est), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))], "n_dates": len(shared), "B": B}
        (ROOT / "results" / f"lookahead_hb_{key}" / "p1_ci.json").write_text(json.dumps(out, indent=1))
        print(key, out)


if __name__ == "__main__":
    main()
