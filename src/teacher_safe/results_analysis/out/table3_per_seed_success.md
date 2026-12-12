**table3_per_seed_success.** Success rate (%) of every trained seed on every map. Seed-level test: Welch t-test on per-seed success (n = seeds per method), the strictest test since each seed is one sample.

| Method | Seed | Map 1 | Map 2 | Map 3 | Map 4 | Mean over maps |
|---|---|---|---|---|---|---|
| PPO | 0 | 46.0 | 36.0 | 94.0 | 54.0 | 57.5 |
| PPO | 1 | 42.0 | 31.0 | 91.0 | 58.0 | 55.5 |
| PPO | 2 | 62.0 | 46.0 | 89.0 | 63.0 | 65.0 |
| PPO | 3 | 65.0 | 43.0 | 96.0 | 72.0 | 69.0 |
| PPO | 4 | 54.0 | 39.0 | 86.0 | 48.0 | 56.8 |
| PPO | mean ± SD | 53.8 ± 9.9 | 39.0 ± 5.9 | 91.2 ± 4.0 | 59.0 ± 9.1 | 60.7 ± 5.9 |
| PPO+aux | 0 | 72.0 | 43.0 | 87.0 | 71.0 | 68.2 |
| PPO+aux | 1 | 66.0 | 43.0 | 98.0 | 63.0 | 67.5 |
| PPO+aux | 2 | 59.0 | 37.0 | 100.0 | 62.0 | 64.5 |
| PPO+aux | 3 | 61.0 | 46.0 | 87.0 | 60.0 | 63.5 |
| PPO+aux | 4 | 66.0 | 41.0 | 97.0 | 68.0 | 68.0 |
| PPO+aux | mean ± SD | 64.8 ± 5.1 | 42.0 ± 3.3 | 93.8 ± 6.3 | 64.8 ± 4.5 | 66.4 ± 2.2 |
| seed index won by aux |  | 3/5 | 4/5 | 3/5 | 3/5 | 13/20 |
| seed-level test |  | 0.069 | 0.357 | 0.461 | 0.251 | Welch 0.103, MWU 0.310 |
