# teacher_safe_v3: ppo_aux built on what the v1 and v2 test data show

`../teacher_safe` (v1) and `../teacher_safe_v2` are untouched. Plain `ppo` is **not retrained**: `ZMAIN.py` copies
`best_ppo_s*` and the goal files from `../teacher_safe/models`, so all three versions compare against the same ppo.
Training budget (200k steps), reward, validation-based checkpoint choice, test goals and reset seeds are unchanged.

## What the v1 / v2 data say (3 seeds x 100 goals, mean ± SD over seeds)

| | ppo | v1 ppo_aux | v2 ppo_aux |
|---|---|---|---|
| map1 success | 62 ± 4 (v1 test) / 61 ± 7 (v2 test) | 66 ± 6 | 59 ± 10 |
| map1 crash (collision + tilt) | 38 ± 4 / 38 ± 6 | **27 ± 6** (p = 0.003) | 36 ± 9 (p = 0.61) |
| map2 success | 40 ± 3 | 44 ± 4 | not tested |
| map2 crash | 58 ± 3 | **48 ± 6** (p = 0.005) | not tested |

1. **v1's aux loss really makes the robot safer** (about 10 points fewer crashes on both maps, paired McNemar).
   It does not show up as more successes because the saved crashes turn into **timeouts**, almost all from
   **seed 2** (v1: 18 and 19 timeouts on map1 / map2, v2: 11; ppo: 0-3). On those goals ppo mostly crashed.
2. **v2's joint training lost the safety gain** (crash 38 -> 36%, p = 0.61, collisions up 19 -> 23%). The aux
   gradient likely loses against the much larger PPO value loss under one shared grad clip, so z is barely shaped.
3. **Tilt is the biggest failure of ppo** (19-33% of episodes). Roll and pitch are not in the observation, and
   the roughness quantity cannot see a straight uphill / downhill slope (each image row stays one distance).
4. **The front clearance did not match the collision rule.** The env ends an episode when the MIN range in
   the front +-45 deg is below 0.3 m. Clearance used the 20th percentile over +-30 deg: a pole or a box corner
   smaller than ~18 beams was invisible, and beams at 30-45 deg were not "front". The shield was active in
   19-31% of the steps of episodes that still ended in a collision.
5. **Slowing down does not stop a tilt.** Shield episodes that ended in a tilt had the highest shield activity
   (33-45% of steps). Speed caps help collisions, not tipping.
6. **The shield turns stuck robots into full timeouts** (v1 map2 seed 2: 19 -> 38 timeouts; all timeouts run
   the full 1000 steps).
7. Noise floor: ppo is the same model in v1 and v2, yet 49 of its 300 episodes changed outcome between the two
   test runs (Gazebo is not deterministic). Gaps of a few points are noise.

## What v3 changes, and why

| part | v2 | v3 | evidence (point above) |
|---|---|---|---|
| aux training | joint, inside the PPO loss (w 0.5) | **back to v1's scheme**: 32 Adam steps (lr 1e-4, w 1.0) on encoder + aux head after each rollout. `AUX_MODE=joint` keeps v2's | 1, 2 |
| aux targets | 6: current clearance + roughness | **15**: the 6 current + **IMU tilt (roll, pitch) after the action** (privileged, not in the obs) + **worst clearance / roughness / tilt over the next second** | 3; current values are a direct function of the input, so they teach z little |
| clearance | 20th pct, front +-30 deg | **min range**, front = the env's collision cone (same beams as `env_core` `front_90`), left / right = the rest | 4 |
| risk head (shield) | 6 outputs | 7: adds worst tilt over the next second (90% quantile) | 3, 5 |
| shield | speed caps + blocked turn + rough nudge | same, plus **tilt steer** (tilt above 18 deg -> turn toward the smoother side) and **stall release** (no 0.25 m of progress in 5 s -> only the hard obstacle limit for 3 s). `SHIELD_TILT=0`, `SHIELD_STALL=0` switch them off | 5, 6 |
| test output | outcome per episode | + start / final goal distance, mean speed, time standing still, max tilt, closest obstacle, start / end x-y; summary with mean ± SD over seeds and McNemar p for success **and** crash | to see where timeouts get stuck next time |
| `compare.py` | | v1 / v2 / v3 table + figure from the CSVs, no Gazebo needed | |

`physics.py` (clearance), `aux.py`, `train.py`, `shield.py`, `test.py`, `ZMAIN.py` changed; `env_*.py`,
`nets_student.py` are identical to v1 / v2. v1 / v2 `ppo_aux` models cannot be loaded here (the aux head has 15
outputs now); plain `ppo` models load fine.

## Run (Gazebo up, from this folder)

    python3 ZMAIN.py                         # copies ppo + goals from ../teacher_safe, trains ppo_aux s0,1,2, tests map1
    # restart Gazebo with the map2 world, then:
    MAP=map2 python3 test.py
    python3 compare.py                       # v1 vs v2 vs v3 table + figure (results/compare.txt, compare.png)

Quick first pass: `SEEDS=0 STEPS=100000 N_TEST=20 python3 ZMAIN.py`.
Ablations: `AUX_MODE=joint`, `SHIELD_TILT=0`, `SHIELD_STALL=0`, `TILT_WARN_DEG=15`.
Note: `test_goals_100_map1.npy` and `test_goals_100_map2.npy` are the same 100 points (same seed); fine as long
as that is intended.
