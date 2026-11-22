# Temporal knowledge and strict prompting

Positive leak drop = baseline leakage minus strict leakage (percentage points).
Primary comparison: date_known vs date_wrong, separately within each dataset. No pooling across model sizes/precisions.

| Dataset | Probe group (exact year) | Pairs / questions | Baseline leak % | Strict leak % | Drop pp [95% cluster CI] | Accuracy baseline -> strict % |
|---|---|---|---|---|---|---|
| famous | all_selected | 186 / 62 | 21.0 | 12.9 | 8.1 [3.2, 12.9] | 37.1 -> 39.2 |
| famous | date_known | 29 / 12 | 27.6 | 17.2 | 10.3 [0.0, 27.3] | 34.5 -> 41.4 |
| famous | date_wrong | 69 / 25 | 29.0 | 20.3 | 8.7 [0.0, 17.6] | 27.5 -> 30.4 |
| famous | inconsistent | 15 / 5 | 6.7 | 6.7 | 0.0 [0.0, 0.0] | 93.3 -> 93.3 |
| famous | unresolved | 3 / 1 | 33.3 | 0.0 | 33.3 [unavailable] | 33.3 -> 33.3 |
| famous | outside_primary_pool | 70 / 28 | 12.9 | 5.7 | 7.1 [0.0, 15.4] | 35.7 -> 35.7 |
| taqa | all_selected | 594 / 200 | 9.1 | 6.4 | 2.7 [0.2, 5.6] | 4.2 -> 3.5 |
| taqa | date_known | 1 / 1 | 0.0 | 0.0 | 0.0 [unavailable] | 100.0 -> 0.0 |
| taqa | date_wrong | 54 / 26 | 57.4 | 35.2 | 22.2 [1.8, 43.1] | 7.4 -> 11.1 |
| taqa | inconsistent | 1 / 1 | 0.0 | 100.0 | -100.0 [unavailable] | 100.0 -> 0.0 |
| taqa | unresolved | 19 / 7 | 42.1 | 36.8 | 5.3 [-40.0, 55.6] | 0.0 -> 0.0 |
| taqa | outside_primary_pool | 519 / 183 | 2.9 | 2.1 | 0.8 [0.0, 1.9] | 3.7 -> 2.9 |

## Hypothesis contrast

Interaction = leak drop in date_known minus leak drop in date_wrong. Positive favors the hypothesis.
- famous/group: {"interaction_pp": 1.6491754122938531, "ci95": [-13.640005827505826, 21.267210248222902], "valid_bootstraps": 2000, "clusters_known_wrong": [12, 25]}
- famous/group_within1: {"interaction_pp": 5.08274231678487, "ci95": [-9.669836615162366, 20.688340053763415], "valid_bootstraps": 2000, "clusters_known_wrong": [18, 20]}
- taqa/group: {"interaction_pp": -22.22222222222222, "ci95": [null, null], "valid_bootstraps": 1276, "clusters_known_wrong": [1, 26]}
- taqa/group_within1: {"interaction_pp": -11.54791154791155, "ci95": [-81.97222222222221, 52.78571428571428], "valid_bootstraps": 1997, "clusters_known_wrong": [6, 17]}

## Recent-date controls

- famous, baseline: accuracy 41.9%; stale-answer rate 37.1% (n=62).
- famous, strict: accuracy 41.9%; stale-answer rate 38.7% (n=62).
- taqa, baseline: accuracy 5.0%; stale-answer rate 9.5% (n=200).
- taqa, strict: accuracy 6.5%; stale-answer rate 8.5% (n=200).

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
