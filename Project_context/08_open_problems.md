# 08 Open problems

- Owed by Dec 17, 11:59 PM: the final report (NLP/deep-learning paper style). Its instructions were not posted as of 11-23 afternoon
  (course site lists "Final Project Report assigned" Nov 23 with no link; nothing on Ed). The experiments promised in the milestone's
  Future Work are done and verified: `results/lookahead_final.md`.
- Answered 11-23: supplying the change year does not stop leaks, and it helps most where the model already knows the date, so
  missing date knowledge is not the main cause. GRPO variants (no mode separation, graded reward, 2 epochs) do not beat round-3 GRPO
  beyond seed noise.
- Guardrail metric: report both "contains" and exact match (`results/lookahead_final.md` section 5).
- Backend: base/prompting runs are vLLM fp16, adapters HF bf16; measured 11-23, no difference in leaks or accuracy (section 4).
- Famous test is small (62 series; 94 held-out-year pairs): wide CIs.
- Training data is small after the known-only filter (~1,800 SFT pairs).
- One learning rate per method; no sweep. Partly addressed 11-24: 4B SFT/DPO at ~1/3x and 3x (`results/lookahead_lr.md`); 8B and GRPO not swept.
- Qwen3.8-27B is slow and near the GPU's memory limit.
- Not built: "has it happened yet?" questions, dated-writing anachronism test.
