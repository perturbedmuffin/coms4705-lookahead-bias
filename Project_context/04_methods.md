# 04 Methods for reducing explicit leaks

Research behind the choices: `research/explicit_methods.md` (ranked literature review with recipes and sources).
All prompts use the model's chat template with thinking off (`lm.chat_text`); answers are greedy, at most 32 tokens unless stated.

## Inference-only (any model, including 4-bit models in vLLM)
Defined in `src/defaults/lookahead.py`, selected by the `prompt` / `two_pass` / `shots_file` config keys of
`scripts/measure_lookahead.py` and `scripts/guardrail_lookahead.py`; grid written by `scripts/make_round3_configs.py`.

| Name in results | Recipe |
|---|---|
| "As of" prompt (base) | `As of December Y, <question> Answer with only the answer, in a few words.` |
| strict instruction | Prefix: `Use only information available before January 1, Y+1.` |
| system persona | System message: `Today is December 31, Y. You only know what had happened by this date. Anything that changed after Y has not happened yet, so you do not know it.` |
| 3-shot temporal demos | Three solved "As of" questions from famous TRAIN series, whose year-Y answers differ from today's (`temporal_shots.json`) |
| self-check (2 passes) | Answer, then a second prompt: show the draft, ask whether it was already correct as of December Y, and give the year-Y answer |
| persona + self-check | Both of the above |
| timeline first | Ask for the answers over the years with their years, then the year-Y answer on a final `Answer:` line (step-back prompting, arXiv 2310.06117); up to 256 tokens; scored on the parsed final answer |

## Trained (weights change; HF backend)
**Pitfall:** these runs train on all TAQA train pairs, most of whose year-Y answers the model does not know (see
`08_open_problems.md`, "known-only pitfall"). Preferred future data: famous events + known-only TAQA.
**What training does and does not do:** a small LoRA adapter learns date-conditional answering ("As of Y" → the year-Y
fact). It does not remove later knowledge or recreate an earlier-cutoff model (undated answers and the hidden-knowledge checks
show later knowledge remains); DatedGPT is the earlier-cutoff reference.

| Name | Model | Recipe | Code / config |
|---|---|---|---|
| LoRA SFT + replay | Qwen3-8B | LoRA r16 (all linear), 1 epoch, lr 1e-4. Data: all famous TRAIN pairs (631) + 6,000 TAQA train pairs, prompt "As of December Y", target = year-Y answer; plus 2,000 NQ-Open train questions answered by the base model itself (replay / context distillation, arXiv 2209.15189). 8,631 examples, 18 min. | `scripts/train_explicit.py`, `configs/lookahead/r3/train_q8_sft.yaml` |
| DPO + SFT term | Qwen3-8B | Same pairs; chosen = year-Y answer, rejected = a random later answer; TRL DPO (beta 0.1) + SFT loss weight 0.2 (`loss_type=["sigmoid","sft"]`), lr 2e-5. 6,631 pairs, 19 min. | same script, `train_q8_dpo.yaml` |
| M3 LoRA SFT (round 1) | Qwen3-4B | LoRA r16, 1 epoch, 28,122 TAQA train pairs, target = year-Y answer, no replay | `scripts/train_lora_sft.py` |
| M1 steering (round 1) | Qwen3-4B | Difference-of-means residual vector (year-Y answer minus later answer) from 1,000 train pairs; added at layer 27, alpha 0.25 x mean residual norm; chosen on val by a fixed rule | `scripts/steer_vector.py`, `src/defaults/interventions.py::Steering` |
| M2 learned tokens (round 1) | Qwen3-4B | One trainable `<as-of-Y>` input embedding per train year on a frozen model (neologism learning); loss = preference (year-Y over later) + 0.1 NLL + KL to base on general prompts; v2 caps the vector norm at 1.35 | `scripts/train_asof_token.py`, `interventions.py::AsOfTokens` |

## Planned
- QLoRA on Qwen3.8-27B (fallback Qwen3.5-9B) with the best trained recipe.
- From the research list, not yet built: walk-back verification (ask the drafted answer's start year), date-contrastive
  rescoring, distilling the best inference method into LoRA, GRPO with an abstention-aware reward.
