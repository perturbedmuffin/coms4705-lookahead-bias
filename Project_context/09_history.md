# 09 History (compressed)

- 2026-11-06: Earlier project (LM default answer distributions, GRPO) run end to end; paused; preserved at tag `default-distributions-v1`.
- 2026-11-07: Pivot to look-ahead bias. TAQA verified and built; answer classifier with tests; go/no-go on Qwen3-1.7B/4B/8B and
  Qwen3.5-4B; Qwen3-4B chosen. Found the vLLM-on-WSL fixes (eager mode, 2048-token profile batch).
- 2026-11-07/08: Round 1 MVP on Qwen3-4B (TAQA): strict prompt, steering, learned tokens (v1 collapsed, v2 norm cap), LoRA SFT;
  hidden-knowledge checks; guardrails; first web page.
- 2026-11-08: Round 2 (implicit hindsight) built and measured, then dropped by team decision and deleted.
- 2026-11-08: Round 3 (explicit only): famous-events dataset (Wikidata, fully checked), seven inference methods, SFT + replay and
  DPO on Qwen3-8B, model scouting (Qwen3.8-27B, Gemma 4 31B downloaded; gpt-oss-20b excluded), DatedGPT reference planned,
  private GitHub repo, `Project_context/` created.
