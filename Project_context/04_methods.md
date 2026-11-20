# 04 Methods

| Method | What | Code |
|---|---|---|
| Baseline | "As of December Y, <question>" | `lookahead.dated_prompt` |
| Strict | + "Use only information available before January 1, Y+1." | `strict_prompt` |
| 3-shot | 3 solved "As of" examples from TRAIN series | `temporal_shots.json` |
| Self-check | answer, then verify against the date (2 passes) | `verify_prompt` |
| Timeline-first | list answers by year, then pick Y | `timeline_prompt` |
| LoRA SFT + replay | train on year-Y answers + general questions the model answered itself | `train_explicit.py` |
| Year-swapped DPO | at Y1 prefer A over B; at Y2 prefer B over A; + SFT term | `train_explicit.py` |
| GRPO pilot (4B) | 8 samples/prompt; if any leaks: -1 per leak, else +1 per correct (TEMPO mode separation) | `train_grpo.py`, `run_grpo.sh` |

- Prompts run on the base model; trained models use the baseline prompt.
- LoRA r16, all linear layers, 1 epoch; 3 training seeds (4B, 8B).
- Fine-tuning teaches date-conditional answering; it does not remove later knowledge.
