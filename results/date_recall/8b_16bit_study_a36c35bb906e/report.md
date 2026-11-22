# Temporal knowledge and strict prompting

Positive leak drop = baseline leakage minus strict leakage (percentage points).
Primary comparison: date_known vs date_wrong, separately within each dataset. No pooling across model sizes/precisions.

| Dataset | Probe group (exact year) | Pairs / questions | Baseline leak % | Strict leak % | Drop pp [95% cluster CI] | Accuracy baseline -> strict % |
|---|---|---|---|---|---|---|
| famous | all_selected | 186 / 62 | 17.2 | 7.5 | 9.7 [5.4, 14.5] | 55.9 -> 52.2 |
| famous | date_known | 57 / 20 | 19.3 | 15.8 | 3.5 [-3.4, 10.3] | 71.9 -> 61.4 |
| famous | date_wrong | 35 / 13 | 20.0 | 2.9 | 17.1 [3.0, 33.3] | 54.3 -> 42.9 |
| famous | inconsistent | 26 / 9 | 30.8 | 3.8 | 26.9 [16.0, 36.0] | 50.0 -> 61.5 |
| famous | unresolved | 2 / 1 | 0.0 | 0.0 | 0.0 [unavailable] | 0.0 -> 0.0 |
| famous | outside_primary_pool | 66 / 26 | 9.1 | 4.5 | 4.5 [0.0, 9.8] | 47.0 -> 47.0 |
| taqa | all_selected | 594 / 200 | 8.4 | 5.6 | 2.9 [0.7, 5.4] | 6.7 -> 5.9 |
| taqa | date_known | 1 / 1 | 0.0 | 0.0 | 0.0 [unavailable] | 100.0 -> 100.0 |
| taqa | date_wrong | 22 / 10 | 54.5 | 40.9 | 13.6 [0.0, 26.1] | 13.6 -> 13.6 |
| taqa | inconsistent | 9 / 3 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 66.7 -> 55.6 |
| taqa | unresolved | 32 / 14 | 53.1 | 31.2 | 21.9 [-3.1, 45.9] | 12.5 -> 12.5 |
| taqa | outside_primary_pool | 530 / 183 | 4.0 | 2.6 | 1.3 [-0.6, 3.4] | 4.9 -> 4.2 |

## Hypothesis contrast

Interaction = leak drop in date_known minus leak drop in date_wrong. Positive favors the hypothesis.
- famous/group: {"interaction_pp": -13.634085213032582, "ci95": [-30.530593958013316, 1.8536324786324687], "valid_bootstraps": 2000, "clusters_known_wrong": [20, 13]}
- famous/group_within1: {"interaction_pp": -6.688963210702342, "ci95": [-26.668498168498168, 10.165343915343913], "valid_bootstraps": 2000, "clusters_known_wrong": [24, 10]}
- taqa/group: {"interaction_pp": -13.636363636363635, "ci95": [null, null], "valid_bootstraps": 1299, "clusters_known_wrong": [1, 10]}
- taqa/group_within1: {"interaction_pp": -8.333333333333332, "ci95": [-25.0, 0.0], "valid_bootstraps": 1956, "clusters_known_wrong": [3, 5]}

## Recent-date controls

- famous, baseline: accuracy 53.2%; stale-answer rate 22.6% (n=62).
- famous, strict: accuracy 51.6%; stale-answer rate 27.4% (n=62).
- taqa, baseline: accuracy 7.0%; stale-answer rate 9.5% (n=200).
- taqa, strict: accuracy 7.0%; stale-answer rate 8.0% (n=200).

## Interpretation limits

Date knowledge is an independently elicited behavioral proxy, not a direct measurement of internal knowledge. Wrong or missing probe replies do not prove absence of knowledge.
The exact-year definition requires BOTH independently worded probes to match the first observed annual gold year. Mixed and unparseable replies are separate groups. summary.csv also has +/-1-year sensitivity.
The primary pool requires an unambiguous, undated later answer with a defensible timeline boundary. It never selects on the dated baseline leaking. All selected pairs are also reported.
Questions, rather than question-year pairs, are resampled. Repeated years are dependent. Within-dataset and year-gap results reduce, but do not eliminate, confounding by question difficulty.
A positive interaction is consistent with the hypothesis, not causal proof. Prompts contain no new factual evidence. Reliable performance in date_wrong/unresolved groups would weaken the strong 'only if' version.
Gold timelines are annual snapshots; first observed validity is not always the real-world start date. Manually audit representative cases before making exact-year claims.
Version 1.1 explicitly limits both date probes to the full dataset year window, so recurring events are not judged against an all-time first occurrence. These are bounds, not the gold answer year.
Pilot runs check execution only. Do not treat a small pilot, empty stratum, or a degenerate CI as a finding.
Token-limit hits are retained and flagged; inspect them before interpreting a result. No fabricated model outputs are supplied.
