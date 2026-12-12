**table1_main_results.** Navigation outcomes per map and pooled over maps (all seeds, same goals and resets for both methods). Success CI: Wilson. p: exact McNemar on paired episodes, PPO+aux vs PPO.

| Map | Method | Seeds | Episodes | Success % [95% CI] | Seed SD | Collision % | Tilt % | Timeout % | Steps (success) | McNemar p (success) |
|---|---|---|---|---|---|---|---|---|---|---|
| Map 1 | PPO | 5 | 500 | 53.8 [49.4, 58.1] | 9.9 | 26.2 | 19.4 | 0.6 | 169 |  |
| Map 1 | PPO+aux | 5 | 500 | 64.8 [60.5, 68.9] | 5.1 | 20.2 | 14.2 | 0.8 | 220 | <0.001 |
| Map 2 | PPO | 5 | 500 | 39.0 [34.8, 43.3] | 5.9 | 27.0 | 32.8 | 1.2 | 176 |  |
| Map 2 | PPO+aux | 5 | 500 | 42.0 [37.8, 46.4] | 3.3 | 25.0 | 29.0 | 4.0 | 185 | 0.245 |
| Map 3 | PPO | 5 | 500 | 91.2 [88.4, 93.4] | 4.0 | 8.2 | 0.0 | 0.6 | 176 |  |
| Map 3 | PPO+aux | 5 | 500 | 93.8 [91.3, 95.6] | 6.3 | 5.6 | 0.0 | 0.6 | 207 | 0.142 |
| Map 4 | PPO | 5 | 500 | 59.0 [54.6, 63.2] | 9.1 | 19.6 | 20.2 | 1.2 | 181 |  |
| Map 4 | PPO+aux | 5 | 500 | 64.8 [60.5, 68.9] | 4.5 | 19.8 | 14.0 | 1.4 | 221 | 0.047 |
| Pooled | PPO | 5 | 2000 | 60.8 [58.6, 62.9] | 5.9 | 20.2 | 18.1 | 0.9 | 176 |  |
| Pooled | PPO+aux | 5 | 2000 | 66.3 [64.2, 68.4] | 2.2 | 17.6 | 14.3 | 1.7 | 210 | <0.001 |
