"""Run bookkeeping: every script writes its config and exact command to results/<run_id>/."""
from __future__ import annotations

import json
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def start_run(config_path: str, **overrides) -> tuple[dict, Path]:
    cfg = yaml.safe_load(open(config_path))
    cfg.update(overrides)
    run_dir = RESULTS / cfg["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = "uv run python " + " ".join(shlex.quote(a) for a in sys.argv)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"command": command, "commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": str(config_path)}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    with open(RESULTS / "COMMANDS.log", "a") as f:
        f.write(f"{meta['started']}\t{commit}\t{cfg['run_id']}\t{command}\n")
    set_seed(cfg.get("seed", 0))
    return cfg, run_dir


def finish_run(run_dir: Path, **extra) -> None:
    meta = json.loads((run_dir / "meta.json").read_text())
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta.update(extra)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
