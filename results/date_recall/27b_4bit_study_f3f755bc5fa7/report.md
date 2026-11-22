# Temporal knowledge and strict prompting

Positive leak drop = baseline leakage minus strict leakage (percentage points).
Primary comparison: date_known vs date_wrong, separately within each dataset. No pooling across model sizes/precisions.

| Dataset | Probe group (exact year) | Pairs / questions | Baseline leak % | Strict leak % | Drop pp [95% cluster CI] | Accuracy baseline -> strict % |
|---|---|---|---|---|---|---|
| famous | all_selected | 186 / 62 | 8.6 | 5.9 | 2.7 [0.5, 4.8] | 72.0 -> 69.9 |
| famous | date_known | 96 / 32 | 4.2 | 1.0 | 3.1 [0.0, 6.2] | 80.2 -> 78.1 |
| famous | date_wrong | 17 / 6 | 17.6 | 11.8 | 5.9 [0.0, 17.6] | 52.9 -> 47.1 |
| famous | inconsistent | 14 / 5 | 14.3 | 14.3 | 0.0 [0.0, 0.0] | 64.3 -> 57.1 |
| famous | outside_primary_pool | 59 / 21 | 11.9 | 10.2 | 1.7 [0.0, 5.5] | 66.1 -> 66.1 |
| taqa | all_selected | 594 / 200 | 8.9 | 8.6 | 0.3 [-1.2, 1.9] | 12.0 -> 11.3 |
| taqa | date_known | 18 / 6 | 11.1 | 11.1 | 0.0 [0.0, 0.0] | 72.2 -> 72.2 |
| taqa | date_wrong | 64 / 25 | 48.4 | 51.6 | -3.1 [-11.4, 3.3] | 14.1 -> 7.8 |
| taqa | inconsistent | 2 / 1 | 0.0 | 0.0 | 0.0 [unavailable] | 100.0 -> 100.0 |
| taqa | outside_primary_pool | 510 / 178 | 3.9 | 3.1 | 0.8 [-0.6, 2.3] | 9.2 -> 9.2 |

## Hypothesis contrast

Interaction = leak drop in date_known minus leak drop in date_wrong. Positive favors the hypothesis.
- famous/group: {"interaction_pp": -2.7573529411764706, "ci95": [-15.740740740740739, 5.747126436781609], "valid_bootstraps": 2000, "clusters_known_wrong": [32, 6]}
- famous/group_within1: {"interaction_pp": -4.112554112554112, "ci95": [-19.365079365079364, 5.714285714285714], "valid_bootstraps": 1996, "clusters_known_wrong": [33, 5]}
- taqa/group: {"interaction_pp": 3.125, "ci95": [-3.3927527761542953, 10.451688923802038], "valid_bootstraps": 1999, "clusters_known_wrong": [6, 25]}
- taqa/group_within1: {"interaction_pp": 4.3478260869565215, "ci95": [-4.878048780487805, 15.911363636363623], "valid_bootstraps": 2000, "clusters_known_wrong": [11, 17]}

## Recent-date controls

- famous, baseline: accuracy 82.3%; stale-answer rate 4.8% (n=62).
- famous, strict: accuracy 83.9%; stale-answer rate 4.8% (n=62).
- taqa, baseline: accuracy 12.0%; stale-answer rate 12.0% (n=200).
- taqa, strict: accuracy 11.5%; stale-answer rate 10.0% (n=200).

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
