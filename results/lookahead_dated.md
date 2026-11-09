# DatedGPT no-leak reference (one seed, greedy, 1.35B instruct models)

datedgpt-Y answers only "As of December Y" questions; it cannot know later facts, so its leak rate is the metric's
false-alarm floor (lucky guesses). datedgpt-2024 answers the same pairs. Rates in %, 95% CI over questions/series.

| Data | pairs | leak, datedgpt-Y | leak, datedgpt-2024 | year-Y acc, datedgpt-Y | year-Y acc, datedgpt-2024 |
|---|---|---|---|---|---|
| famous | 440 | 0.5 [0.0, 1.1] | 10.2 [5.2, 16.1] | 18.0 [11.4, 25.2] | 10.0 [4.8, 16.7] |
| taqa | 8398 | 0.7 [0.5, 1.0] | 0.9 [0.6, 1.3] | 0.9 [0.6, 1.2] | 0.9 [0.7, 1.3] |
