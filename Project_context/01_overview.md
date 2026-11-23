# 01 Overview

- **Task:** "As of December 2014, who is US President?" → correct "Barack Obama"; leak "Joe Biden".
- **Scope:** explicit leaks only. Implicit hindsight dropped (owner, 11-22).
- **Goal:** halve leaks on held-out data; keep TriviaQA/NQ within 2 points; don't win by refusing.
- **Models:** Qwen3-4B, Qwen3-8B, Qwen3.8-27B (4-bit, as far as the GPU allows).
- **Methods:** baseline prompt + strict, 3-shot, self-check, timeline-first (prompts) + LoRA SFT, year-swapped DPO (trained). Proposal also commits to a TEMPO-inspired RLVR (GRPO) pilot on Qwen3-4B (done 11-19, 3 seeds; `scripts/train_grpo.py`).
- **Team:** COMS 4705, three students. Proposal handed in Nov 11 (`course/COMS4705_Proposal_Look_Ahead_Bias.pdf`); milestone handed in Nov 23; final report due Dec 17, 11:59 PM. Repo: github.com/perturbedmuffin/coms4705-lookahead-bias (private).
- **Constraints:** one RTX 3090 Ti, no paid APIs, no gated models.
