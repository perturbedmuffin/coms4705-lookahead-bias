GRPO pilot at lr 1e-5 (seed 0), superseded on 2026-11-19 by lr 5e-5 (Project_context/02_decisions.md).
Training barely moved the policy: KL ~0.02 at the end; sampled leak rate 7.9% (first quarter) -> 6.8% (last quarter).
Eval (Qwen3-4B; famous leak train/held-out, famous acc, TAQA known leak train/held-out): 17.5 / 9.6, 38.0, 46.3 / 46.3
(baseline 19.4 / 13.8, 37.4, 49.3 / 48.3); guardrails pass. Folders: train (adapter, metrics), famous, taqa, guard.
