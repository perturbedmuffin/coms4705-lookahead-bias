# Wikipedia article attention and temporal leakage

This directory contains the full candidate article mapping and a November 2026 spot-check. **The 11 verified traffic rows establish that the measurement can be retrieved. They are a convenience sample. Corpus-wide popularity ranks and the popularity-by-prompt analysis have yet to be run.**

## How we built the data

1. **Pin the question universe.** We used repository commit [854da8a](https://github.com/perturbedmuffin/coms4705-lookahead-bias/tree/854da8a0b4c308795e70cfe6619e9e7bcdc57c80). We read the Famous and TAQA train, validation, and test question files in `data/lookahead/` and kept one row per question across all query years. The mapping has **19,654 rows and 11 columns**. It includes 19,530 TAQA questions, 123 eligible Famous questions, and one source-only Famous timeline question (Chief Justice of the United States) with no usable cutoff. The source-only row has no evaluation ID.
2. **Preserve the evaluation cohorts.** We marked the 262 shared questions in the three saved date-recall runs (62 Famous and 200 TAQA). We also marked the scored test cohort (62 Famous and 1,808 TAQA). The TAQA scored cohort is the union of `known` and `sample` in `eval_ids_test.json`, with ID `18351` removed because the same question is in Famous training. The flags let us join the traffic feature to existing results by `(dataset, question_id)` while preserving year-specific outcomes as separate observations.
3. **Choose an English Wikipedia article for each question.** For TAQA, the repo's `entity` field preserves the original Wikipedia source-page title. For Famous, we mapped the question to its stable subject, such as the competition, award, or office, with category-specific winners or officeholders lists where appropriate. CEO questions use the company page, such as Google for the Google CEO question. Those broader proxies are explicitly labeled. `famous_titles.tsv` records the manual overrides and types of match. The questions map to **10,821 distinct candidate titles** before redirect resolution.
4. **Choose a fixed traffic window and verify it.** We used **November 1–30, 2026 UTC** for all sample pages. We queried Wikimedia's per-article monthly API for English Wikipedia (`en.wikipedia`), all access modes (`all-access`), and Wikimedia's `user` agent class. We recorded 11 returned totals (six Famous and five TAQA), with the exact API URL on every row. For example, the [Super Bowl API response](https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/Super_Bowl/monthly/20261101/20261130) returned 71,765. We fetched the requested article statistics directly without a bulk Wikimedia archive.
5. **Resolve and rank at scale.** The collector resolves title redirects and flags disambiguation pages using the MediaWiki Action API. It sums a complete set of daily counts when available and queries the monthly endpoint when daily coverage is incomplete or outside the available window. Missing counts and disambiguation pages stay unranked. When a redirect lands on a section, its traffic is measured for the target article and the section is logged. Questions mapped to the same canonical article share a count. The collector outputs within-dataset and pooled rankings, gives ties the same rank, and reports coverage and median views both per question and per unique canonical article.

## Reproduction

From the repository root, rebuild the candidate CSV and collect the fixed study-cohort snapshot. Supply an email address or public contact URL in the collector's Wikimedia User-Agent header.

```bash
python3 experiments/wikipedia_pageviews/build_question_mapping.py
python3 experiments/wikipedia_pageviews/collect_pageviews.py \
  --month 2026-11 --scope date-recall --contact YOUR_CONTACT
```

The collector uses Python's standard library. Other scope options are `scored-test` and `all`. Outputs go under `snapshots/YYYY-MM/`, with cached lookups for the same month so a rerun can resume or expand to another cohort. The checked-in spot-check CSV records direct API responses. The collector output is the input for the full analysis. The candidate CSV was rebuilt and compared byte for byte. Redirects, missing values, a monthly fallback, ranking, and cache reuse were checked with offline fixtures.

## Final-report use

**Methods draft.** We assigned each undated question a stable English Wikipedia article and used the number of pageviews classified as user traffic across all access modes in November 2026 as a retrospective proxy for article attention. For TAQA, we used the original source article. For Famous questions, we used the article for the series, award, office, or organization, with category-specific lists where appropriate. The collector resolves redirects to canonical articles and leaves missing or ambiguous matches unranked. Each historical query year for the same question inherits its article's traffic value.

**Analysis plan.** First report mapping coverage and the distribution of `log1p(pageviews)` by dataset, with both question-weighted and unique-page summaries. Then join pageviews to paired baseline and strict-prompt outcomes by `(dataset, question_id)`. Estimate how the paired leakage reduction varies across popularity levels **within each dataset and model**, preserving the existing TAQA known-pair filter and distinguishing held-out years where relevant. Cluster uncertainty by canonical article when multiple questions or years share a traffic measurement. Report whether the result is sensitive to broad organization and section-level proxies and whether the popularity ranges overlap between datasets.

**Interpretation.** November 2026 traffic measures recent article attention and can reflect news, seasonality, or interest in a broader topic. It cannot establish popularity at a historical query date or which facts the model saw in training. This design can test the association between the proxy and baseline leakage or strict-prompt effectiveness. A causal claim about knowledge or popularity would require additional evidence.

## Sources

- [MediaWiki Action API and redirects](https://www.mediawiki.org/wiki/API:Query)
- [MediaWiki pageviews property](https://www.mediawiki.org/wiki/Extension:PageViewInfo)
- [Wikimedia Analytics API pageview reference](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html)
