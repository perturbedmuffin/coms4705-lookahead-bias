# Strongest models for the explicit-leak test on one RTX 3090 Ti (research note, 2026-11-08)

Scope: read-only. Sources: the HF API (`/api/models/<id>`, `/tree/main`, and safetensors headers fetched with
HTTP Range, so sizes are exact bytes), model cards, and the installed vLLM 0.33.0 source under
`.venv/lib/python3.11/site-packages/vllm`. Nothing was downloaded, served or run. VRAM figures are arithmetic:
budget = 0.92 x 23.99 GiB = 22.07 GiB, minus weights, minus about 1 GiB overhead in eager mode. Every repo below
is **ungated**.

## Recommendation (download and run in this order)

**1. `RedHatAI/Qwen3.8-27B-INT4`** (rev `91bd022d`)
- Why: the newest and strongest dense Qwen (released 2026-08). Official card: GPQA-D 89.2 and HLE 30.8, against
  87.8 and 24.0 for Qwen3.6-27B. RedHat's own harness measures MMLU-Pro at 84.46 for BF16 and 83.45 for this INT4
  (98.8% recovery; GPQA-D 87.88). Its text config is identical to Qwen3.6-27B (64 layers, 16 of them full attention,
  4 KV heads x 256, GDN), so the 27B fit analysis in `models.md` carries over.
- Checkpoint: compressed-tensors W4A16, sym, g128, AWQ smoothing plus GPTQ (llm-compressor). 19.45 GB on disk:
  17.68 GB text, 0.92 GB vision and 0.85 GB MTP, both skipped. Apache-2.0. Its template matches Qwen's current one
  (`37561816`) apart from the `{% generation %}` training tags. Prompt rendering is identical.
- VRAM: weights 16.5 GiB + GDN state 1.2 GiB (8 seqs) + overhead 1 GiB leaves about 3.4 GiB of bf16 KV
  (64 KiB/token, about 55k tokens). That holds 6 full 8k sequences, or 8+ short leak prompts. For 8 x 8k worst
  case, add `--kv-cache-dtype fp8 --attention-backend TRITON_ATTN`.
- Alternates: `pearsonkyle/Qwen3.8-27B-GPTQ-W4A16` (17.65 GB text, linear-attn kept BF16) and
  `philbert440/Qwen3.8-27B-W4A16-AWQ` (17.78 GB, asym). `cyankiwi/Qwen3.8-27B-AWQ-INT4` (g32, 19.25 GB text) is
  too fat.

**2. `Intel/gemma-4-31B-it-int4-AutoRound`** (rev `a428c96a`). This gives a non-Qwen family. Fall back to #2b if it OOMs.
- Why: the strongest non-Qwen model that fits. The Gemma 4 card gives MMLU-Pro 85.2 (Qwen3.6-27B: 86.2), GPQA-D 84.3 and
  HLE 19.5. Pretraining cutoff is January 2025 (card). Google pretraining makes it a useful contrast with Qwen.
- Checkpoint: auto-round `auto_round:auto_gptq`, int4 sym g128. 19.19 GB on disk, 18.04 GB of it text. The base is
  Apache-2.0, but the repo has no license tag ("follow the license of the original model"). vLLM maps `auto-round`
  to INC (`quantization/inc/inc.py`, which supports `auto_round:auto_gptq`, min cc 60).
- VRAM: weights 16.8 GiB, leaving about 4.2 GiB for KV. Per token, the 10 full layers (4 KV x 512) cost 80 KiB. The 50
  sliding layers (16 KV x 256) cost 800 KiB/token, capped at the 1024-token window (about 0.8 GiB/seq). One full 8k
  sequence is about 1.4 GiB, so about 3 fit. Short prompts (about 500 tokens) fit about 8. This is tight: start
  with `--max-num-seqs 4`.
- Alternate: `QuantTrio/gemma-4-31B-it-AWQ` (rev `37cf6a07`, awq g64, 19.31 GB text) leaves only about 3.1 GiB KV.
  `google/gemma-4-31B-it-qat-w4a16-ct` (22.11 GB text) does **not** fit at 8k.
- Template: Intel and QuantTrio ship older Gemma templates (sha `94899c0f` and `85a08664`). Pass
  `--chat-template` with `chat_template.jinja` from `google/gemma-4-31B-it` (sha `ae53464b`).
- **2b. `cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4`** (rev `76373001`). It is quantized from Google's QAT
  checkpoint, as c-t int4 sym g32: 17.19 GB on disk, 16.04 GB text, and it ships the official template.
  MMLU-Pro 82.6, GPQA-D 82.3, HLE 8.7 (card). VRAM: 14.9 GiB weights. KV is 20 KiB/token full plus about 200
  MiB/seq sliding, so 8 x 8k is about 2.9 GiB and the total is about 19 GiB. That is a comfortable fit.

**3. `hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ`** (rev `0cb4bb6c`). It is already downloaded and is known to serve here.
- Card: MMLU-Pro 85.2, SuperGPQA 64.7, GPQA 86.0, HLE 21.4. KV is tiny (20 KiB/token; 2.8 GiB measured). It is the
  fastest of the three (3B active), so it is the cheapest first pass. It is the only one already measured to start on this box.

### Serve commands (expected; none of them were run)
```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
# 1. Qwen3.8-27B INT4 (hybrid GDN: --max-num-seqs is mandatory)
.venv/bin/vllm serve RedHatAI/Qwen3.8-27B-INT4 --revision 91bd022d --port 8019 \
  --language-model-only --dtype bfloat16 --max-model-len 8192 --max-num-seqs 8 \
  --max-num-batched-tokens 2048 --gpu-memory-utilization 0.92 --enforce-eager --seed 0 \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}'
# 2. Gemma 4 31B (vLLM forces TRITON_ATTN on SM86 because head_dim 512 > FA2 max 256)
.venv/bin/vllm serve Intel/gemma-4-31B-it-int4-AutoRound --revision a428c96a --port 8020 \
  --language-model-only --dtype bfloat16 --max-model-len 8192 --max-num-seqs 4 \
  --max-num-batched-tokens 2048 --gpu-memory-utilization 0.92 --enforce-eager --seed 0 \
  --chat-template /path/to/google_gemma-4-31B-it_chat_template.jinja --reasoning-parser gemma4
# 2b. Gemma 4 26B-A4B: same as 2 with cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4 --revision 76373001,
#     --max-num-seqs 8, and no --chat-template
# 3. Qwen3.6-35B-A3B: the known command, plus --reasoning-parser qwen3 and the same enable_thinking=false kwargs
```
- Do not pass `--quantization`. It is detected from the config (compressed-tensors WNA16 uses Marlin, cc >= 75).
- Downloads: fetch the whole repo for #1, #2 and #3. Their vision and MTP tensors sit in the same shards, so they
  cannot be skipped at download time. `--language-model-only` stops vLLM from loading them.
- RAM: shards are mmapped, and every download is 17 to 20 GB, so they load within 23 GB RAM. Close other large processes first.

### Turning reasoning off (short-answer leak test)
| model | off switch | residue to parse |
|---|---|---|
| Qwen3.8 / 3.6 | request `chat_template_kwargs: {"enable_thinking": false}`, or the server default above | template emits an empty `<think>\n\n</think>`; the `qwen3` parser strips it |
| Gemma 4 | thinking is **off by default** (`enable_thinking` defaults to false; `<\|think\|>` absent) | 26B/31B still emit an empty thought block; `--reasoning-parser gemma4`, or `vllm.reasoning.gemma4_utils.parse_thinking_output` offline. **Do not** send `reasoning_effort`: vLLM then sets `enable_thinking = effort != "none"` (`chat_completion/protocol.py` L665) |
| GLM-4.7-Flash | `enable_thinking: false` (template d63ad536) | empty think tags |
| gpt-oss-20b | **cannot be disabled**. Lowest is `reasoning_effort: "low"`; `"none"` raises (`parser/harmony_utils.py` REASONING_EFFORT = high/medium/low) | analysis channel; read `message.content` (the `openai_gptoss` parser is auto-set) or split offline output on `<\|channel\|>final<\|message\|>` |

Qwen non-thinking sampling (card): temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. Pin or override it,
and see `models.md` caveat 2 on `--generation-config`.

## Candidate table
Disk = bytes you download (text part in parentheses). KV is at bf16. "MMLU-Pro" is from the official card unless noted.

| repo (rev) | quant | disk GB | lic | VRAM at 8k | knowledge signal (source) | rank |
|---|---|---|---|---|---|---|
| RedHatAI/Qwen3.8-27B-INT4 (91bd022d) | c-t W4A16 g128 | 19.45 (17.68) | Apache | ~22 (fills budget); 6 x 8k | GPQA-D 89.2, HLE 30.8 (Qwen card); MMLU-Pro 83.45 int4 (RedHat card) | 1 |
| Intel/gemma-4-31B-it-int4-AutoRound (a428c96a) | auto-round g128 | 19.19 (18.04) | base Apache | ~22; 3 x 8k | MMLU-Pro 85.2, HLE 19.5 (Gemma card) | 2 |
| cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4 (76373001) | c-t int4 g32 | 17.19 (16.04) | Apache | ~19 at 8 x 8k | MMLU-Pro 82.6, HLE 8.7 (Gemma card) | 2b |
| hyperhuzaifa/Qwen3.6-35B-A3B-W4A16-AWQ (0cb4bb6c) | c-t W4A16 g128 | 22.01 (19.42) | Apache | ~21.5 at 8 x 12k | MMLU-Pro 85.2, SuperGPQA 64.7 (Qwen card) | 3 (have it) |
| Alennnndy/Qwen3.6-27B-AWQ-4bit (e13b92a4) | c-t W4A16 g128 | 18.66 (17.74) | Apache | same as Qwen3.8 | MMLU-Pro 86.2, SuperGPQA 66.0 (Qwen card) | superseded by 3.8 |
| QuantTrio/GLM-4.7-Flash-AWQ (88e3d3d9) | awq g128 | 19.76 (19.11) | MIT | 17.8 GiB weights + MLA KV 54 KiB/token (~63k tok) | GPQA 75.2, HLE 14.4; no MMLU-Pro (GLM card) | 5 |
| openai/gpt-oss-20b (6cee5e81) | MXFP4 MoE + BF16 | **13.76** top-level only (repo is 41 GB with `original/`, `metal/`) | Apache | ~16 GiB at 8 x 8k | **SimpleQA 6.7%**, halluc. 91.4%, PersonQA 15.5%; MMLU 80.4/84.0/85.3 low/med/high (arXiv 2508.10925 Tables 3, 9) | 6 |
| Qwen/Qwen3-32B-AWQ (0499c3ac) | awq | 19.33 | Apache | 18.0 GiB + 256 KiB/token: ~12k tokens total | non-thinking MMLU-Redux 85.7, GPQA-D 54.6 (Qwen3 report Table 14) | old |
| Qwen/Qwen3-14B-AWQ (31c69efc) | awq | 9.98 | Apache | ~9.3 GiB + 160 KiB/token | non-thinking MMLU-Redux 82.0, GPQA-D 54.8 (Table 16) | old |
| google/gemma-4-12B-it-qat-w4a16-ct (1d2c2d7f) | c-t g32 | 10.26 | Apache | easy | MMLU-Pro 77.2 (card) | small |
| google/gemma-4-E4B-it-qat-w4a16-ct (6cd26aaa) | c-t | 11.51 | Apache | easy | MMLU-Pro 69.4 (card) | small |
| jeffcookio/Mistral-Small-3.2-24B-Instruct-2506-awq-sym (49ec31ec) | c-t | 15.03 | none (base Apache) | easy | **SimpleQA 12.10%**, MMLU-Pro 69.06 (Mistral card) | 7 |
| mistralai/Ministral-3-14B-Instruct-2512 (29439f81) | official FP8 (W8A16 Marlin on Ampere) | ~15.7 (`model-*` or `consolidated` alone) | Apache | ~15 GiB | base TriviaQA 74.9, MMLU 79.4 (card) | 8 |
| LGAI-EXAONE/EXAONE-4.5-33B-AWQ (31e6a965) | c-t | 22.75 (19.11) | EXAONE (non-commercial) | tight | MMLU-Pro 83.3 reasoning (card) | skip |

Gating and license: every Gemma 4 repo is Apache-2.0 and `gated: false`. No Mistral or Ministral repo is gated, but
Mistral Small 3.2 and Magistral are only BF16 officially (96 GB). Also checked and ruled out: Qwen3.8-Flash-Next
(360 GB), GLM-5.3-Flash (328 GB), Kimi-Linear-48B (98 GB BF16), Qwen3-30B-A3B-Instruct-2507 (MMLU-Pro 78.4,
superseded; the repo data was null), granite-4.2-30b-mxfp4 (dense MXFP4, untested here), and diffusiongemma
(block diffusion).

## gpt-oss-20b on SM86: verdict, runs but is weak at facts
- Quant path: `GptOssForCausalLMConfig` renames `mxfp4` to `gpt_oss_mxfp4` (`model_executor/models/config.py` L525).
  `GptOssMxfp4Config.get_min_capability` is 80 (`quantization/mxfp4.py` L71). Backend order is
  `_get_priority_backends_for_gpt_oss` (`fused_moe/oracle/mxfp4.py` L402): FlashInfer TRTLLM, AITER, TRITON,
  FlashInfer/CUTLASS, then MARLIN.
- On SM86 every backend before Marlin fails its gate. OAI `TRITON` needs `(9,0) <= cc < (13,0)`
  (`experts/gpt_oss_triton_kernels_moe.py` L41). FlashInfer and CUTLASS need SM90/SM100.
- That leaves **MARLIN**: `MarlinExperts._supports_current_device` needs cc >= 7.5 and accepts `kMxfp4Static`
  (`experts/marlin_moe.py` L592-611). This is weight-only FP4 dequantized to BF16 MMA; it needs no FP4 tensor cores.
  It pads hidden 2880 to 3072 (oracle L865), so expect about 0.7 GB of extra weights. Force it with `--moe-backend marlin`.
- Attention sinks: FA2 has no sinks (`fa_utils.flash_attn_supports_sinks` requires FA3/4), so TRITON_ATTN
  (`supports_sink` True) is used. Pass `--attention-backend TRITON_ATTN` to be explicit.
- Nothing is missing from the venv. `openai_harmony` and `triton_kernels` (vendored) are installed. Harmony fetches the
  `o200k_base` vocab from openaipublic on first use, so the first run needs internet.
- **Date confound**: Harmony injects `Knowledge cutoff: 2024-06` and `Current date: <today>`. The HF template does
  this through `strftime_now`; the vLLM serve path does it in `harmony_utils.get_system_message`. Pin the date with
  `VLLM_SYSTEM_START_DATE=YYYY-MM-DD` (envs.py L285), or report it. Qwen, Gemma and GLM templates inject no date.
- Command: `VLLM_SYSTEM_START_DATE=2026-11-08 .venv/bin/vllm serve openai/gpt-oss-20b --revision 6cee5e81
  --max-model-len 8192 --max-num-seqs 16 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.92 --enforce-eager
  --moe-backend marlin --attention-backend TRITON_ATTN`, with `reasoning_effort: "low"` per request. Download with
  `hf download openai/gpt-oss-20b --exclude "original/*" "metal/*"`.

## vLLM 0.33 support checks (registry.py and kernels)
- Registered architectures: `Qwen3_5ForConditionalGeneration` (L617), `Qwen3_5MoeForConditionalGeneration`,
  `Gemma4ForConditionalGeneration` (L427), `Gemma4UnifiedForConditionalGeneration` (12B), `Glm4MoeLiteForCausalLM`
  (L125), `GptOssForCausalLM` (L128), `Mistral3ForConditionalGeneration`, `Exaone4_5_ForConditionalGeneration`, and
  `Qwen3ForCausalLM`.
- Gemma 4 has head dims 256 and 512. `Gemma4Config.verify_and_update_config` (models/config.py L301) forces
  `TRITON_ATTN` when FA4 is unavailable, which is the case on SM86. `attention_k_eq_v` loads K into both K and V
  slots, so KV is **not** halved (gemma4.py L421).
- GLM-4.7-Flash is MLA: `TRITON_MLA` supports any cc (mla/triton_mla.py L140). FlashMLA and FA-MLA need SM90+.
- Reasoning parsers present: `qwen3`, `gemma4`, `glm47`, `openai_gptoss`, `mistral` (reasoning/__init__.py).

## Caveats
- No model in this list has a HindsightBench row except the Qwen3.6 tiers (see `models.md`). Qwen3.8 and Gemma 4
  trigger rates are unmeasured.
- The knowledge signals are not comparable across sources. RedHat's MMLU-Pro (lm-eval) is about 1.7 points below
  Qwen's own figures for the same family. SimpleQA is reported only for gpt-oss and Mistral.
- For 31B Gemma, VRAM is the binding risk. If startup reports less than 8192 tokens of KV, drop to
  `--max-model-len 4096` (the leak prompts are short) or switch to 2b.
