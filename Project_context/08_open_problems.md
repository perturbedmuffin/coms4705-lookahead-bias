# 08 Open problems and next steps

## Next steps (in order)
1. Run the round-3 grid on Qwen3.8-27B and Gemma 4 31B; run Qwen3.6-35B-A3B through a local vLLM server (offline load fails).
2. DatedGPT no-leak reference: matched-year models on year-Y questions, datedgpt-2024 on the same questions (configs ready).
3. QLoRA (needs `bitsandbytes`) of the best trained recipe on Qwen3.8-27B, fallback Qwen3.5-9B; same benchmarks.
4. Regenerate the web page (`scripts/build_site.py`) from current results; it still shows round 1 only.

## Open questions for the team / TAs
- Implicit hindsight: dropped for now; revisit only after the TA conversation (`02_decisions.md` has the one-line record).
- Question formats beyond "As of": balanced "has it happened yet?" yes/no questions, counting questions, and dated
  writing with anachronism detection were proposed (`05_evaluation.md`); not built pending the owner's choice.

## Known weaknesses
- One seed everywhere; CIs reflect question sampling only.
- Lucky guesses inflate the leak rate (hand audit in `05_evaluation.md`); the DatedGPT reference should quantify it.
- TAQA is obscure: year-Y accuracy is 2-5%, so "raise the year-Y answer" mostly teaches facts there. Famous events fix this
  but are small (62 test series), so CIs are wide.
- Trained methods (8B) and inference methods are not equally tuned: trained methods use one learning rate each, no sweep.
- Guardrails use local scoring; SimpleQA is an approximation of its LLM-graded metric.
- Prompt methods applied to guardrail questions use Y = 2018; other choices of Y were not tested.
- Round-1 numbers used the HF backend and round-3 numbers vLLM; small differences between them are within noise but not zero.
