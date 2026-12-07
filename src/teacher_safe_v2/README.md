# teacher_safe_v2: one improvement iteration on ppo_aux and ppo_aux_shield

`../teacher_safe` is untouched (the fallback the paper is written on). Plain `ppo` is not retrained here:
its models are copied from `../teacher_safe/models`. `ppo_aux_shield_raw` needs no retraining either
(it reuses the v2 ppo_aux model and gets the same v2 shield logic, so the z vs raw comparison stays fair).

## What changed vs teacher_safe

| part | teacher_safe (v1) | v2 | why |
|---|---|---|---|
| aux loss (ppo_aux) | 32 extra Adam steps on the encoder after each rollout, separate optimizer, lr 1e-4 | added to the PPO loss on every PPO minibatch: same Adam, same grad clipping, weight `AUX_W` = 0.5 (`aux.AuxPolicy`) | v1 moved z under the actor/critic between updates: ppo_aux had 7% timeouts vs 0.3% for ppo |
| risk head (shield) | MSE: predicts the mean of the worst next-second value | quantile (pinball) loss: 10th percentile of clearance, 90th of roughness, more steps, lr 1e-3 | the mean under-predicts danger about half the time |
| `rough_max` (z shield) | 95th pct of the future roughness labels | 95th pct of the risk head's own recent predictions | calibrates the cap to what the head outputs |
| shield action | caps forward speed only | same caps, plus: blocked front -> turn at least 0.4 toward the freer side; rough ahead -> small turn toward a clearly smoother side | v1 stalls in front of obstacles (shield timeouts 15% on map2) and only crawls over rocks |

Files: `aux.py` (new: AuxPolicy, RiskHead, losses), `train.py`, `shield.py`, `test.py`, `ZMAIN.py` changed.
`physics.py`, `env_*.py`, `nets_student.py` are identical to teacher_safe.

## Setup (once): reuse the trained ppo

    mkdir -p models
    cp ../teacher_safe/models/best_ppo_s*.zip ../teacher_safe/models/best_ppo_s*.done models/
    cp ../teacher_safe/models/*goals*.npy models/        # same validation / test goals

## Run (Gazebo up, from this folder)

    python3 ZMAIN.py                         # trains ppo_aux s0,1,2 (200k steps), then tests all 4 runs
    MAP=map2 python3 test.py                 # test only, on the second world
    AUX_W=1.0 python3 ZMAIN.py               # other aux weight (delete models/best_ppo_aux_* first)
