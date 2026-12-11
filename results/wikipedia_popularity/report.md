# Wikipedia article attention and temporal leakage

We joined saved test answers to November 2026 English Wikipedia article views by dataset and question ID.
Each model and dataset has its own regression with query-year fixed effects and article-clustered intervals.
The slope is the change in leakage in percentage points per tenfold increase in views plus one. Intervals are 95% and pointwise.

| Dataset | Questions with views | Canonical articles | Median views per matched question |
|---|---:|---:|---:|
| famous | 60/62 | 60 | 27,445 |
| taqa | 1,802/1,808 | 1,503 | 644 |

## Baseline leakage

| Model | Dataset | Pool | Matched pairs | Leakage | Slope [95% CI] | Holm p |
|---|---|---|---:|---:|---:|---:|
| 4B | famous | all | 890/915 | 18.5% | -3.4 [-15.2, +8.4] | 0.619 |
| 4B | taqa | known | 1,303/1,309 | 49.1% | -7.8 [-13.6, -2.0] | 0.032 |
| 8B | famous | all | 890/915 | 12.4% | -6.3 [-14.3, +1.8] | 0.377 |
| 8B | taqa | known | 833/840 | 51.5% | -9.6 [-15.6, -3.6] | 0.00914 |
| 27B | famous | all | 890/915 | 9.4% | -2.4 [-7.0, +2.2] | 0.619 |
| 27B | taqa | known | 625/632 | 33.8% | -16.8 [-23.4, -10.2] | 3.87e-06 |

## Sensitivity to the question pool and article mapping

| Model | Dataset | Condition | Matched pairs | Slope [95% CI] |
|---|---|---|---:|---:|
| 4B | famous | without section redirects or company proxies | 856 | -7.1 [-16.3, +2.2] |
| 4B | taqa | without section redirects or company proxies | 1,295 | -7.7 [-13.5, -1.9] |
| 4B | taqa | all eligible saved pairs | 8,368 | +1.1 [-0.3, +2.5] |
| 4B | taqa | random TAQA question sample | 6,942 | +0.1 [-0.8, +1.1] |
| 8B | famous | without section redirects or company proxies | 856 | -8.4 [-16.1, -0.7] |
| 8B | taqa | without section redirects or company proxies | 833 | -9.6 [-15.6, -3.6] |
| 8B | taqa | all eligible saved pairs | 8,368 | +1.3 [+0.1, +2.5] |
| 8B | taqa | random TAQA question sample | 6,942 | +0.1 [-0.9, +1.1] |
| 27B | famous | without section redirects or company proxies | 856 | -2.8 [-7.8, +2.2] |
| 27B | taqa | without section redirects or company proxies | 622 | -16.7 [-23.3, -10.1] |
| 27B | taqa | all eligible saved pairs | 1,810 | -3.4 [-6.7, -0.2] |

## Baseline-to-strict leakage reduction

We subtract the strict outcome from the baseline outcome on the same question-year pairs. Positive slopes indicate greater leakage reduction at higher traffic.

| Model | Dataset | Matched pairs | Mean leakage reduction | Slope [95% CI] | Holm p |
|---|---|---:|---:|---:|---:|
| 4B | famous | 890 | +8.2 pp | +1.0 [-5.5, +7.4] | 1 |
| 4B | taqa | 1,303 | +7.0 pp | +0.9 [-4.0, +5.8] | 1 |
| 8B | famous | 890 | +5.7 pp | -1.5 [-5.4, +2.5] | 1 |
| 8B | taqa | 833 | +12.1 pp | +4.8 [+0.3, +9.3] | 0.209 |
| 27B | famous | 890 | +2.2 pp | +1.1 [-2.3, +4.6] | 1 |
| 27B | taqa | 625 | +0.8 pp | -0.6 [-3.0, +1.7] | 1 |

The all-pairs TAQA pool includes the known-enriched evaluation subset. The 27B run only evaluated the known ID list. The two random-sample rows use the separate TAQA sample for the 4B and 8B baselines.
Article traffic measures recent attention to an article. The results are associations with that proxy and can vary with question selection and mapping scope.

See the experiment README for the archive, exclusions, and output definitions.
