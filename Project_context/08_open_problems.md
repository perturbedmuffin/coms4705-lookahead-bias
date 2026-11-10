# 08 Open problems

- Guardrail metric: "contains" favors long answers; decide whether pass needs exact match too (flips 4B strict, 27B DPO to fail).
- Famous test is small (62 series; 94 held-out-year pairs): wide CIs.
- Training data is small after the known-only filter (~1,800 SFT pairs).
- One learning rate per method; no sweep.
- Qwen3.8-27B is slow and near the GPU's memory limit.
- Implicit hindsight paused (TA conversation).
- Not built: "has it happened yet?" questions, dated-writing anachronism test.
