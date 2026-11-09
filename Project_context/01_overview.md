# 01 Overview

- **Task:** "As of December 2014, who is US President?" → correct "Barack Obama"; leak "Joe Biden".
- **Scope:** explicit leaks only. Implicit hindsight paused until the TA conversation.
- **Goal:** halve leaks on held-out data; keep TriviaQA/NQ within 2 points; don't win by refusing.
- **Models:** Qwen3-4B, Qwen3-8B, Qwen3.8-27B (4-bit, as far as the GPU allows).
- **Methods:** baseline prompt + strict, 3-shot, self-check, timeline-first (prompts) + LoRA SFT, year-swapped DPO (trained).
- **Team:** COMS 4705, three students; proposal due Nov 11. Repo: github.com/perturbedmuffin/coms4705-lookahead-bias (private).
- **Constraints:** one RTX 3090 Ti, no paid APIs, no gated models.
