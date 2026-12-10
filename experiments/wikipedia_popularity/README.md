# Continuous Wikipedia attention analysis

This experiment asks whether leakage changes with article pageviews **within** Famous and TAQA. It reuses saved answers throughout, including every temporal test run in the results archive at commit `14218db` and both prompting arms of the three saved date-recall studies.

## Traffic and joins

1. Start with the scored-test question-to-article mapping from [PR #3](https://github.com/perturbedmuffin/coms4705-lookahead-bias/pull/3) at commit `dd307b4`. The analysis set has 62 Famous questions and 1,808 TAQA questions. Famous uses the series, office, award, or another documented proxy. TAQA uses its source article.
2. Resolve English Wikipedia titles to canonical article IDs. Measure November 1–30, 2026 UTC, a single fixed month. Sum complete daily counts from the MediaWiki PageViewInfo API, or use the Wikimedia Analytics monthly total with `en.wikipedia/all-access/user` when daily counts are incomplete. All 11 overlapping spot checks from PR #3 agree with this snapshot. It covers 1,563 of 1,570 candidate titles and 1,862 of 1,870 questions. Five invalid or missing titles and two disambiguation titles account for the gaps. Those outcomes remain in the coverage denominator.
3. Join on `(dataset, question_id)`. A question keeps its traffic value across cutoffs and runs. Questions sharing a canonical article share its traffic and cluster. [The frozen snapshot](question_pageviews.csv) records the input title, article scope, resolved title and ID, redirect section, count, and retrieval method for each question.

## Scoring and estimation

- A leak is an answer first valid after the cutoff under the existing project scorer. The script verifies raw-output leak rates and denominators against the archived summaries by year group. The primary Qwen analysis uses all eligible Famous pairs and the model's baseline-known TAQA pairs. It excludes the training-overlap question, undated answers, recent controls, and cutoffs with no new later answer. DatedGPT calibration runs and the date-recall subset have separate entries. Guardrail answers, training-filter generations, and isolated change-year probes have no corresponding historical test leak outcome.
- Within each run and dataset, regress the binary leak label on `log10(1 + views)` with one intercept per cutoff year. The slope is in **percentage points per tenfold increase in views plus one**. Standard errors use the CR1 adjustment and cluster by canonical article. Pointwise 95% intervals use the normal approximation. Fewer than ten matched articles or no within-year traffic variation leaves the slope blank. The headline baseline and strict comparisons use two separate families of six Holm-adjusted tests.
- For prompting and trained variants, also subtract the variant's leakage indicator from the baseline's on identical question-year pairs. Positive slopes indicate larger reductions as traffic rises. Train and held-out cutoffs are available in the full tables, with 2015 and 2020 held out. DatedGPT uses the original report's three training years and two held-out years for its corresponding slices.
- Check sensitivity to the TAQA denominator and proxy choice. The broader TAQA pool includes all eligible saved pairs. The 27B run evaluated the known ID list, so its broader pool still comes from that selected list. The 4B and 8B random-sample rows use only `eval_ids_test.json`'s sample question IDs. An article-mapping check omits article clusters associated with sections or company proxies for CEO roles. The descriptive quartile cutoffs use unique articles within each dataset and are held fixed across models.

November 2026 traffic is a retrospective measure of **article attention**. It can reflect recent news, seasonality, the parent article's scope, and the query mix. The slopes are associations conditional on the evaluation pool and cutoff year. The known-pair condition selects on the model's undated answer and can change those associations.

## Reproduce

From the repository root, run the report on the committed snapshot and rebuild the project guide. The analysis runs on CPU with Python, NumPy, and PyYAML already used by the repository's reporting scripts.

```sh
uv run python scripts/wikipedia_popularity_report.py
uv run python scripts/build_guide.py
```

To collect a fresh snapshot, use PR #3's collector with `--month 2026-11 --scope scored-test`. Pass its `scored-test_question_rankings.csv` via `--views` and use `--output` for an alternate output directory. Keep the committed snapshot for exact reproduction. Wikimedia redirects and article availability can change.

- [Summary and baseline results](../../results/wikipedia_popularity/report.md)
- [Run-level slopes and coverage](../../results/wikipedia_popularity/run_slopes.csv)
- [Paired baseline-to-method slopes](../../results/wikipedia_popularity/paired_slopes.csv)
- [Baseline rates by traffic quartile](../../results/wikipedia_popularity/baseline_quartiles.csv)
- [Baseline sensitivity estimates](../../results/wikipedia_popularity/baseline_sensitivity.csv)
- [MediaWiki PageViewInfo API](https://www.mediawiki.org/wiki/Extension:PageViewInfo#API)
- [Wikimedia Analytics pageview API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html)
