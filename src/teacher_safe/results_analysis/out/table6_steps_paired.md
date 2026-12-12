**table6_steps_paired.** Episode length on pairs that both methods solved (same seed, goal and reset), so goal difficulty does not bias the comparison. Wilcoxon signed-rank test.

| Map | Pairs both succeed | PPO steps median [IQR] | PPO+aux steps median [IQR] | Median paired diff | Mean ratio aux/PPO | Wilcoxon p |
|---|---|---|---|---|---|---|
| Map 1 | 208 | 122 [52, 197] | 144 [50, 269] | +11 | 1.37 | <0.001 |
| Map 2 | 130 | 76 [23, 148] | 78 [24, 179] | +0 | 1.23 | 0.226 |
| Map 3 | 429 | 156 [108, 219] | 182 [121, 260] | +8 | 1.32 | <0.001 |
| Map 4 | 210 | 122 [54, 209] | 143 [46, 265] | +7 | 1.36 | <0.001 |
| Pooled | 977 | 127 [67, 208] | 154 [71, 254] | +7 | 1.33 | <0.001 |
