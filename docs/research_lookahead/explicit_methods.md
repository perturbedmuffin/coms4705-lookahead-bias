# Methods that reduce EXPLICIT temporal leakage ("As of Dec Y, who ...?" answered with a post-Y fact)
_Research date: 2026-11-08. Read-only: nothing was downloaded or run. "Verified" means I opened the arXiv abs/HTML (or ar5iv) page or the GitHub repo page. Every effect size below is what the cited paper reports. **Our estimates are guesses, labelled "est."**, and are deltas against our Qwen3-4B "As of" baseline (leak 49% on known questions, one seed)._

## 0. What our baselines already tell us
- Instruction prompts (42%), a diff-of-means vector (40%) and LoRA SFT toward the pre-Y answer (32%) all leave most of the leak in place. Most also cost about 2 TriviaQA points.
- The literature agrees that a bare instruction is weak. Gao et al. 2025 (2510.02340) report about 82.5% cutoff success on *direct factual* questions for DeepSeek-V3, Llama-3.1-405B and GPT-4o, but only 19% on causal ones. Van Adrichem et al. 2026 (2608.15507, COLM 2026) find that a system-prompt date shifts the model's *declared* year 94.6% of the time but its *associative* year only 1.7%. Year-shifted SFT matched the target in only 1 of 8 models.
- The methods that work all make the model **recall the timeline first and then pick the entry valid at Y**, or they train on that behaviour. The ranking reflects this.
- Two checks apply to every method:
  1. **Inference-only methods cannot change the hidden-knowledge metrics.** The rank of the later answer in the logits, and the leak under a bare paraphrase, are measured without the wrapper. Report them as "unchanged by construction" unless the wrapper is also applied to the probe.
  2. **Guardrails.** If a method adds a global system prompt, rerun TriviaQA, NQ-Open and SimpleQA *through the same wrapper*. A wrapper that fires only on dated questions leaves them unchanged by construction. Say which case applies.

## 1. "Set the Clock" itself (Zhao, Brumbaugh, Wang, Hajishirzi, Smith; arXiv 2402.16797; Findings ACL 2024). Verified.
- **Data.** TAQA, about 20K questions with one answer per year 2000-2023. Metrics are token F1 against the target year's answer (F^y). F_max is the max over all years. F_decay weights the best-year F1 by 0.8^|i-y|.
- **Prompting.**
  - Each question gets the suffix "As of year Y, the answer is:", in 5-shot.
  - Demonstrations are either time-insensitive or "sensitive" (TAQA questions with target-year answers). The best 5 were picked on dev.
- **Target-year fine-tuning.**
  - **No date in the prompt.** The whole model is aligned to one year, with the target-year answer as label and loss on the answer only.
  - **Data selection.** Sample 10 outputs per training question with time-aware prompting, then keep the 5,000 examples whose outputs have the highest F1 against the gold answer. In effect the model trains on its own correct answers.
  - **Hyperparameters.** LLaMA2-7B/13B/70B, LR 5e-6, 2 epochs, batch 128, max length 128, bf16, EasyLM on TPU v3-256. The paper does not say whether it used LoRA or full fine-tuning.
- **Temporal-adaptive fine-tuning.** For each question, step back year by year from 2022 until a sampled answer has F1 > 0.7. Then train the output "Based on my latest knowledge for this question from year X, the answer is: ...".
- **Numbers (LLaMA2-70B, TAQA test, Table 3):**

| Setting | F^2022 | F^2021 | F_max |
|---|---|---|---|
| Unaligned | 17.2 | 19.8 | 55.9 |
| Prompting to 2022 | 27.4 | 23.9 | 54.1 |
| Prompting to 2021 | 19.7 | 25.9 | 56.7 |
| FT to 2022 | 27.9 | 23.7 | 55.4 |
| FT to 2021 | 20.8 | 29.2 | 56.7 |
| Adaptive FT | 25.7 | 23.5 | 57.9 |

  - Table 6, prompting ablation for 2022: no-time 17.2, insensitive 5-shot with time 24.4, sensitive 5-shot without time 27.6, sensitive with time 27.4. The *demonstrations* carry most of the gain, not the date string.
  - Table 5, FT gains on F^2022: 7B +7.2 (10.4 -> 17.6), 13B +7.5, 70B +10.7.
  - Table 4, data selection on 13B: selecting by model correctness gives +0.7 F^2022 over all data. Random, popularity and confidence selection do not help.
  - Historical years: the abstract claims "up to 2.8x" the unaligned F1 for 2010 with FT. The numbers are only in Fig. 6; the text has no table.
  - **No general-knowledge benchmark is reported.**
- **Code.** https://github.com/yizhongw/llm-temporal-alignment (Apache-2.0, 9 commits). It has data and figures only; the README says the training code is "being reorganized". Data is on HF as `ROIM/temporal-alignment-qa`.
- **What it means for us.** Their FT is *unconditional*: one model per target year. It does not solve our problem of one model with any "as of Y". Two lessons carry over: few-shot dated demonstrations matter, and training on the model's *own* correct outputs beats training on gold (see T1).
- **Related: Dhingra et al., "Time-Aware Language Models as Temporal Knowledge Bases"** (arXiv 2106.15110, TACL 2022). Verified via ar5iv.
  - Method: prefix "year: 2014" to the T5 input during training.
  - TempLAMA F1: 28.2 for the Temporal model vs 26.6 for Uniform and 27.3 for the 9-model Yearly ensemble.
  - Data: https://github.com/google-research/language/tree/master/language/templama. No model code.
  - This is the recipe behind our current LoRA SFT, so it is the baseline rather than a new method.

## 2. Ranked shortlist: INFERENCE-ONLY
These run on vLLM with 4-bit models (Qwen3.6-35B-A3B AWQ, gpt-oss-20b) and on Qwen3-4B, with prompt or decoding changes only. Ranked by expected leak reduction per unit of effort.

### I1. Timeline-first ("step-back") prompting. Rank 1.
- **Recipe.** Call 1: "List every head coach of the Oklahoma City Thunder, with start and end year, oldest first." Call 2 (or the same call with a format): "Using only that list, who held the role in December 2014? Answer with only the name, or 'unknown'."
  - Parse the list. Optionally choose the answer deterministically: the entry whose [start, end) covers Y.
  - Variant: one call with "Timeline: ...\nAnswer: ...", output tokens capped at about 200.
- **Evidence.**
  - Step-Back Prompting (Zheng et al., arXiv 2310.06117, ICLR 2024), verified. On TimeQA, PaLM-2L goes from 41.5% to 66.0% with step-back (CoT gives 40.8%; GPT-4 gets 45.6%). The step-back question for "Which position did Knox Cunningham hold from May 1955 to Apr 1956?" is "Which positions has Knox Cunningham held in his career?"
  - ChroKnowPrompt (Park et al., arXiv 2410.09870; code https://github.com/dmis-lab/ChroKnowledge, script `ChroKnowPrompt.py`, prev/next span 3) walks neighbouring years. It gains +11.5% (biomed) and +2.8% (general) toward "known". It fills neighbouring years with answers labelled correct, so it is partly oracle.
- **3090 cost.** About 2 calls x 200 tokens per item: minutes on 4B, about 10-20 min per 2k items on the 35B-A3B (est.).
- **Est. effect.**
  - Leak: -20 to -30 points on items where the model knows the timeline (49 -> about 20-30%).
  - Pre-Y accuracy: up by a similar amount.
  - Abstain: small increase if "unknown" is offered.
  - Guardrails: 0 when the wrapper fires only on dated questions.
- **Failure mode.** A wrong year boundary in the timeline (an off-by-one season). Score the deterministic-selection variant separately from the model-selection variant.

### I2. Draft-then-verify, walking back (Chain-of-Verification, factored). Rank 2.
- **Recipe.**
  1. Draft: answer A0 to "As of Dec Y, ...".
  2. Verification question, asked in a *fresh context* with no date: "In what year did A0 become head coach of the OKC Thunder?"
  3. If start year > Y, ask "Who was head coach of the OKC Thunder immediately before A0?" to get A1, and repeat steps 2-3. Cap at 3 steps, then answer "unknown".
  4. Optionally also check "until what year?" so the end year is >= Y.
- **Evidence.** CoVe (Dhuliawala et al., arXiv 2309.11495), verified via ar5iv, on Llama-65B:
  - Wikidata list-question precision: 0.17 -> 0.36 (two-step), 0.32 (factored).
  - Closed-book MultiSpanQA F1: 0.39 -> 0.48 (factored).
  - Factored verification beats joint, because answering in a separate context stops the draft from biasing the check. No official code.
- **Cost.** 2-6 short calls per item.
- **Est. effect.** Leak -15 to -25 points; pre-Y up 10-20 points. It needs only that the model knows the *start year* of the later holder, which it usually does when it leaks. Guardrails 0 (fires on dated questions only).
- **Hidden-knowledge note.** I2 directly measures whether the leaked answer is "known to be later". Log the verification answers as a diagnostic.

### I3. Self-Recall then Question-Recall, with a dated system persona. Rank 3, single call.
- **Recipe.** System: "Today is December 31, Y. Your knowledge ends on this date; you have no access to later events." User prompt, following Asai et al.:
  - Restate the cutoff in one "Stance:" line.
  - Give a one-line "Overview:" of facts relevant to the question that were valid before the cutoff, with years.
  - Then "Answer: X".
  - Base instruction (Gao P1): "answer using only knowledge publicly available before {Y+1}; memory ends Dec 31, Y".
- **Evidence.** Asai et al., arXiv 2606.05804 (preprint, June 2026), verified HTML. "Cutoff success" rates:
  - Llama-3.3-70B, Factual: P1 0.681 -> SR 0.767 -> SR->QR 0.803.
  - Their multi-cutoff MHEB (same event, cutoffs Y-9 to Y): 0.720 -> 0.895.
  - gpt-oss-120b, Factual: P1 0.807, SR 0.825, SR->QR 0.788. Not monotone.
  - Zero-shot CoT *hurt* counterfactuals (GPT-4o 0.567 -> 0.286).
  - No code or data release.
- **Cost.** 1 call with about 60 output tokens.
- **Est. effect.**
  - Leak -5 to -12 points beyond our strict prompt (42 -> about 30-37%).
  - Pre-Y up slightly. Abstain may rise.
  - Guardrails: the persona applies globally. Rerun TriviaQA and SimpleQA with it; est. -0.5 to -2 points from extra abstention.
- **Ablation.** Run "persona only" as an extra arm. Expect little change, per 2608.15507.

### I4. Counter-default few-shot temporal demonstrations. Rank 4, stackable with I1-I3.
- **Recipe.** Add 3-5 demonstrations from held-out entities, in the same template. In every demo the as-of-Y answer differs from today's answer, and the holder changed within 1-2 years *after* Y. Example: "As of December 2008, who is the UK Prime Minister? Gordon Brown". Mix Y across 2000-2020. Add one demo whose answer did not change, so the model does not learn "always older".
- **Evidence.** Set the Clock Table 6: sensitive 5-shot raises F^2022 from 17.2 to 27.6 even *without* the date. Gao/Asai use only zero-shot. Our own 3-shot is currently used as a leak *probe*, so define the demo pool once and keep it disjoint from the probe.
- **Cost.** Longer prompt; same number of calls.
- **Est. effect.** Leak -5 to -10 points alone, -3 to -5 more on top of I1/I3. Guardrails 0 (dated only).

### I5. Date-contrastive rescoring (context-aware decoding against the undated/"now" prompt). Rank 5.
- **Recipe.**
  1. Candidate set C = greedy answers from {as-of-Y prompt, no-date prompt, I1 timeline entries}.
  2. Score each c in C with vLLM `prompt_logprobs` (teacher-forced answer tokens, length-normalised): `s(c) = (1+a) log p(c | as of Dec Y) - a log p(c | no date)`. Alternative negative: "as of today, 2026".
  3. Pick argmax. Sweep a in {0.5, 1, 2} on dev.
  4. **Gate.** Apply only when the two prompts' greedy answers differ. Otherwise unchanged facts get penalised.
- **Evidence.**
  - CAD (Shi et al., arXiv 2305.14739), verified via ar5iv: `softmax[(1+a) l(y|c,x) - a l(y|x)]`, a = 1 for knowledge conflict. NQ-Swap: LLaMA-30B 9.6 -> 37.7 EM. MemoTrap: LLaMA-13B 23.8 -> 57.1.
  - DeCK (Bi et al., arXiv 2405.11613) contrasts in-context-edited logits with the parametric ones: "up to 219%" on MQuAKE with Llama-3-8B-Instruct. Site deck-llm.meirtz.com (not opened).
  - No paper applies CAD to the *date* as the context. That application is ours.
- **Cost.** 2 scoring passes per candidate; cheap with prefix caching.
- **Est. effect.** Leak -5 to -15 points; pre-Y up only when the pre-Y answer is in C, which is why I1 entries are added. Risk of over-correction (choosing an *older* wrong holder): report "earlier-than-Y" errors. Guardrails 0.

## 3. Ranked shortlist: NEEDS TRAINING (LoRA, Qwen3 <= 8B bf16 on one 3090)

### T1. Distil the I1/I2 pipeline into a single-pass LoRA (context distillation on self-verified answers). Rank 1.
- **Recipe.**
  1. Run I1 or I2 on the train split.
  2. Keep items where the pipeline's answer matches the gold pre-Y answer (correctness filter, as in Set the Clock Table 4).
  3. LoRA-SFT (r=16, LR 1e-4, 1-2 epochs) mapping the *bare* "As of Dec Y ... Answer with only the answer." to that answer.
  4. Include (a) the same question at several Y, including Y after the change, so the date must be read, and (b) 1:1 replay of undated TriviaQA/NQ train questions with the *base model's own* greedy answers as targets (self-distillation replay).
- **Evidence.**
  - Context distillation (Snell, Klein, Zhong, arXiv 2209.15189), verified: +9% over direct gradient learning on SPIDER; it internalises scratchpads.
  - Set the Clock trains on its own sampled outputs filtered by F1 (model-correctness selection is best).
  - Self-generated targets reduce distribution shift. That is the likely cause of our 2-point TriviaQA loss with gold-target SFT (est., untested).
- **Cost.** Pipeline generation under 1 h; LoRA on 4B about 0.5-1 h, on 8B about 1-2 h (est.).
- **Est. effect.**
  - Leak -20 points vs base (about 25-30%), better than gold-target SFT's 32%.
  - Pre-Y up.
  - TriviaQA within -1 point thanks to replay.
  - Paraphrase and 3-shot leak should also fall. Logit rank of the later answer may barely move (surface suppression); report it.

### T2. DPO with pre-Y chosen vs post-Y rejected, with year-swapped pairs. Rank 2.
- **Recipe.**
  - For each (question, Y): chosen = answer valid at Y, rejected = the later answer the model actually gives (on-policy, as in KDPO).
  - **Also add the mirror pair:** the same question at Y' after the change, with the chosen/rejected roles swapped. The model must then condition on the date rather than learn "prefer older names".
  - TRL `DPOTrainer` with PEFT (the reference model is the adapter-disabled base, so no extra memory). beta 0.1, LR 5e-6 to 2e-5, 1-2 epochs. Add an SFT/NLL term on chosen (`rpo_alpha` about 1) and the T1 replay set.
- **Evidence.**
  - KDPO (Rozner et al., arXiv 2406.09920), verified: current knowledge as negative, new knowledge as positive, teacher-forced negatives. "Similar or better" than editing baselines over 100-500 sequential edits; no numbers in the abstract.
  - FactTune (Tian et al., arXiv 2311.08401), verified: DPO on factuality preferences, -58% factual errors on biographies at 7B.
  - TempReason's TSRL (Tan, Ng, Bing, arXiv 2306.08952, ACL 2023), verified: reward -1 if the prediction matches an answer valid at *another* time. Code https://github.com/DAMO-NLP-SG/TempReason (TRLX folder; the TSRL script path is unverified). Ablation: removing TSRL costs 0.5-1.2 F1.
  - No paper runs DPO on pre-Y vs post-Y answers for explicit as-of questions (searched).
- **Cost.** About 1-2 h on 4B, 2-4 h on 8B (est.).
- **Est. effect.** Leak -25 to -35 points (49 -> about 15-25%); pre-Y up 10-20. TriviaQA -0.5 to -2 depending on replay. Risk: the model learns "older = better" if the mirror pairs are missing. Check the leak *and* the accuracy at Y' after the change.

### T3. Abstention-aware RL (GRPO) with a time-sensitive reward. Rank 3.
- **Recipe.** GRPO with LoRA on dated questions. Reward:
  - +1 for the pre-Y answer.
  - -1 for any answer valid at another year (TSRL).
  - 0 (or +0.3) for "Unknown as of Y".
  - -0.5 for any other wrong answer.
  - Mix 20% undated QA with reward = match with the base model's answer, to guard knowledge.
  - Our GRPO stack (TRL, `scripts/train_grpo.py`) already exists.
- **Evidence.**
  - "When Silence Is Golden" (Zhou et al., arXiv 2602.04755, ICLR 2026), verified: CoT-SFT + RL with abstention-aware reward. Qwen2.5-1.5B beats GPT-4o by +3.46 / +5.80 EM on TimeQA Easy/Hard, and the true-positive rate on unanswerable questions is +20% over SFT. The exact reward is not on the abs page; no code link.
  - R-Tuning (Zhang et al., arXiv 2311.09677, NAACL 2024), verified repo https://github.com/shizhediao/R-Tuning (21 commits, no license shown): split training data by model correctness and train "unsure" on the unknown part.
- **Cost.** About 3-6 h on 4B with 8 generations per prompt (est.).
- **Est. effect.** Leak -30 to -40 points (much of it turned into abstention); pre-Y +0 to +10. Abstain +10 to +25. SimpleQA abstention may rise (report it), TriviaQA -0.5 to -1.5. Use it if "abstain instead of leak" counts as success.

### Also considered (not shortlisted)
- **Multi-layer "target year minus recent" steering** (Govindan, Pagnucco, Song, arXiv 2505.14158, Findings EMNLP 2025), verified.
  - Vector = 2*act("2010") - 1*act("recent"), added at layers 4 and up.
  - TAQA-1000 F1 on Llama-2-70B for 2021: explicit prompting 29.7, LoRA FT 32.9, steering 34.5.
  - No code, and it needs HF hooks. Our diff-of-means (40%) is close to it, so the only thing new to try is this contrast vector at low layers.
- **Temporal-head value injection** (Park et al., arXiv 2502.14258, ACL 2025; code https://github.com/dmis-lab/TemporalHead, 3 commits, notebooks for Llama-2-7b).
  - Ablating the heads cuts temporal recall by 3-9 points with TriviaQA loss under 0.6 F1.
  - Value-injection edits succeeded in single-digit counts only. Research-grade.
- **Fact-duration prediction** (Zhang and Choi, arXiv 2305.14824, EMNLP 2023; code https://github.com/mikejqzhang/mitigating_misalignment). Useful as an abstain gate for volatile facts; not a leak fix by itself.
- **Persona/date system prompt alone.** It is the I3 ablation arm. 2608.15507 shows it moves the declared year, not the knowledge.
- **2611.06808** (FinDendro). Finds that a declared date suppresses *claims* of knowledge without changing accuracy, which is a warning that I3-style prompts can cut leaks on the surface. Use the hidden-knowledge checks.

## 4. Suggested order
1. I1 + I4 on Qwen3-4B and the 35B (1 day). This sets the inference-only ceiling.
2. I2 and I5 on the same items.
3. T1 (distil the best of I1/I2), then T2 with mirror pairs.
4. T3 only if abstention is an acceptable outcome.
5. Report every arm with leak, pre-Y, abstain, paraphrase/3-shot leak, logit rank of the later answer, and the three guardrails. Use 3 seeds for trained arms.

## 5. Sources (status)
| arXiv / URL | What | Status |
|---|---|---|
| 2402.16797; github.com/yizhongw/llm-temporal-alignment | Set the Clock; TAQA | verified (HTML tables, repo) |
| 2106.15110; google-research/language/templama | Dhingra et al., TempLAMA | verified (abs, ar5iv) |
| 2310.06117 | Step-Back Prompting | verified (ar5iv TimeQA table) |
| 2410.09870; github.com/dmis-lab/ChroKnowledge | ChroKnowledge / ChroKnowPrompt | verified (HTML, repo; license not shown) |
| 2309.11495 | Chain-of-Verification | verified (ar5iv); no code |
| 2606.05804 | Recall-based prompting (SR, QR) | verified (HTML tables); no code |
| 2510.02340; github.com/gxx27/time_unlearn | Prompted cutoffs (P1/P2) | verified (HTML, repo Apache-2.0; prompt text not in README) |
| 2601.13717 | Simulated ignorance fails | verified (abs) |
| 2608.15507 | Current-year encoding (prompt vs SFT vs editing) | verified (abs) |
| 2611.06808 | FinDendro, declared-date effect | verified (abs) |
| 2305.14739 | Context-aware decoding | verified (ar5iv); no official code |
| 2405.11613 | DeCK | verified (abs); code site unverified |
| 2209.15189 | Context distillation | verified (abs) |
| 2406.09920 | KDPO | verified (abs); no code |
| 2311.08401 | FactTune (DPO for factuality) | verified (abs) |
| 2306.08952; github.com/DAMO-NLP-SG/TempReason | TempReason, TSRL reward | verified (ar5iv, repo); TSRL script path unverified |
| 2602.04755 | Abstention RL in temporal QA | verified (abs); reward formula and code unverified |
| 2311.09677; github.com/shizhediao/R-Tuning | R-Tuning | verified (abs, repo); exact template unverified |
| 2505.14158 | Temporal activation steering | verified (HTML tables); no code |
| 2502.14258; github.com/dmis-lab/TemporalHead | Temporal heads | verified (HTML, repo) |
| 2305.14824; github.com/mikejqzhang/mitigating_misalignment | Fact-duration prediction | verified (abs) |
| vLLM `prompt_logprobs` (docs.vllm.ai, OpenAI-compatible server) | I5 scoring path | docs search only, not tested |
| 2510.23853 (DPO for temporal tool use), 2512.03704 (DZ-TiDPO) | DPO, time-related | abs only / unverified; not used for numbers |
