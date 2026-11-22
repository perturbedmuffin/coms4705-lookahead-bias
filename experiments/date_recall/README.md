# Date recall and strict prompting

This folder contains the exact v1.1 inference script and scorer used for Jaehyung Park's three completed Colab study runs,
plus offline tests, input snapshots, the original Colab workflow, and an audit that regenerates the milestone's date-recall tables.
The original SFT/DPO/GRPO experiments remain in the main project pipeline.

## Question and protocol

Hypothesis: prompting helps models apply temporal knowledge they already have, but cannot reliably supply missing facts.
The observable prediction is a larger baseline-to-strict leak reduction when two separately worded date probes both recover the
answer's start year than when both return incorrect years. This extends the original prompt comparison by measuring date recall
independently; it does not add the probe answers to the historical question.

1. Sample 62 famous and 200 TAQA questions before generation, using seed 4705 and profile `study`.
2. Ask an undated question. The primary comparison requires a unique later-answer match and an identifiable annual start.
3. Ask two differently worded start-year probes in separate contexts. Both must match the gold first-observed year exactly for
   `date_known`; both must be numeric and wrong for `date_wrong`. Mixed or unparseable replies are excluded from that comparison.
4. Evaluate both the ordinary "As of" prompt and the strict cutoff prompt for every historical question, in fresh contexts,
   regardless of probe correctness. Neither probe replies nor correctness feedback are provided to historical QA.
5. Compare each group's baseline-minus-strict leakage reduction. The interaction is the correct-date group's reduction minus
   the wrong-date group's reduction. Positive values favor the prediction. Jointly resample whole questions 2,000 times to retain
   dependence across years and groups. Recent-date controls, answer accuracy, abstentions, and truncation flags are also retained.

Famous questions yield 186 dated pairs; TAQA yields 594. Table 1 additionally uses the original milestone's known-pair definition,
whereas Table 2 uses the eligible probe groups. Their TAQA denominators differ. Annual snapshots give first-observed validity,
not an exact appointment date; first-year-censored or ambiguous boundaries are excluded. Eligibility never depends on a dated
baseline leak. Full TAQA timelines are joined from the original public dataset rather than inferred from sparse cutoff records.

## Completed results

| Model | Precision | Famous interaction, pp [95% CI] | TAQA correct-date questions |
|---|---|---|---:|
| Qwen3-4B | FP16 | +1.6 [-13.6, 21.3] | 1 |
| Qwen3-8B | FP16 | -13.6 [-30.5, 1.9] | 1 |
| Qwen3.8-27B | NF4, BF16 compute | -2.8 [-15.7, 5.7] | 6 |

All famous intervals include zero. These runs do not establish that date-correct questions benefit more from strict prompting;
the broad hypothesis remains unconfirmed. Wrong date replies do not identify absent internal knowledge, and difficulty or other
historical knowledge can differ between groups. The checkpoints also differ in model family and precision, so this is not a
controlled model-size comparison. General TriviaQA/NQ guardrails were not rerun for this subset.

Examples from the saved outputs: 8B recalls Pichai's 2015 appointment but still names him as Google CEO in 2014 under both prompts.
4B misdates Newsom's start to 2011 rather than 2019, but strict correctly names Schwarzenegger as California's governor in 2008.
Individual cases illustrate why recall and application differ; the group estimates and confidence intervals determine the conclusion.

## Files

- `test_temporal_hypothesis.py`: exact executed v1.1 inference, selection, caching, scoring, and analysis code.
- `project_scorer.py`: exact scorer snapshot used in those runs. SHA-256 values in every `settings.json` identify both files.
- `tests_hypothesis.py`: eight offline tests, including a synthetic end-to-end interaction and exclusion/censoring checks.
- `data/`: compressed eligible input records and provenance, including original project commit and file hashes.
- `audit_results.py`: validates the recorded raw files, reconstructs all tasks and labels, and regenerates aggregate results and tables.
- `colab/Temporal_Knowledge_Colab_v2.ipynb` and `colab/Temporal_Hypothesis_Colab.zip`: the original notebook and setup bundle used
  for the Colab workflow. The notebook patches the initial setup bundle to v1.1; the plain Python files here are the resulting
  executed version. Upload the notebook to Colab, run its setup cell, and choose the ZIP when prompted.
- `../../results/date_recall/`: the three completed study runs, unpacked without changing their bytes, and a checksum manifest.

## Reproduce the saved analysis without a GPU

From the repository root, with Python 3.11 or later:

```sh
python3 -m pip install -r experiments/date_recall/requirements-analysis.txt
python3 experiments/date_recall/audit_results.py
python3 project_documents/milestone/make_tables.py
```

The audit uses only saved files and NumPy. It verifies all prompts, responses, script/scorer hashes, identical sampled inputs,
labels, group counts, rates, and primary bootstrap intervals. It writes `results/date_recall/verified_results.json` and the
milestone's `date_recall_rows.tex`, `diagnostic_probes.tex`, and `diagnostic_overall.tex`. The existing table generator includes
the subset rows, so regenerating Table 1 preserves the additions. Recorded per-run outputs remain unchanged.

Run the offline tests and check the sample plan:

```sh
cd experiments/date_recall
python3 -m unittest -v tests_hypothesis
python3 test_temporal_hypothesis.py plan --profile study
```

The tests use clearly synthetic fixtures; the committed study results are the actual Colab outputs. Building reports requires
Matplotlib; model weights, CUDA, and network access are unnecessary for these checks.

## Run inference again

Use a Colab GPU runtime with CUDA-enabled PyTorch already installed, then install `requirements.txt`. Set the original notebook's
`PROFILE = 'study'` and `MODELS = ['4b', '8b', '27b']`. The script runs models sequentially. FP16 8B needs sufficient GPU memory;
27B uses 4-bit NF4. An A100 can run the three recorded precision choices. Auto precision is hardware dependent, so explicit flags
are preferable when reproducing the recorded study.

Equivalent commands from `experiments/date_recall`, with an output directory outside the preserved results:

```sh
python3 test_temporal_hypothesis.py run --model 4b --profile study --precision 16bit --max-new-tokens 64 --batch-size 2 --seed 4705 --output /path/to/new-results
python3 test_temporal_hypothesis.py run --model 8b --profile study --precision 16bit --max-new-tokens 64 --batch-size 2 --seed 4705 --output /path/to/new-results
python3 test_temporal_hypothesis.py run --model 27b --profile study --precision 4bit --max-new-tokens 64 --batch-size 2 --seed 4705 --output /path/to/new-results
```

Each committed run records its immutable model and TAQA dataset revisions, environment, settings, and runtime. For replication,
pass those `revision` and `raw_taqa.revision` values with `--revision` and `--dataset-revision`. The first inference run
can download the original TAQA annual timelines, or accept `--taqa-raw /path/to/test.jsonl`. Prompt generation is greedy with
thinking disabled, 64 answer tokens, and 12 probe tokens. Resume is allowed only for matching settings and provenance.
