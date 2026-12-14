# teacher_safe_rp: teacher_safe + roll and pitch in the proprioception input

Copy of `../teacher_safe` with ONE change: the proprioception (`prop`) input has 6 values instead of 4.

| index | value | normalised as |
|---|---|---|
| 0 | goal distance | `2 min(d/10, 1) - 1` (unchanged) |
| 1 | goal heading | `h / pi` (unchanged) |
| 2 | **roll** (IMU) | `roll / 30 deg`, clipped to [-1, 1] (30 deg = the tilt limit that ends an episode) |
| 3 | **pitch** (IMU) | `pitch / 30 deg`, clipped to [-1, 1] |
| 4 | linear speed | `v / v_max` (unchanged) |
| 5 | angular speed | `w / w_max` (unchanged) |

Same order and scaling as the GAN project (`src/gan_v1`).

Code changed: `env_core.py` (prop_size 6, passes roll / pitch), `env_utils.py` (`navigation_feats`;
`augment_prop_norm` still corrupts only v, w), `nets_student.py` (default prop_size 6).
Everything else (reward, PPO settings, aux loss, shield, test, statistics) is identical.
`models/` starts with the same validation and test goal files as `../teacher_safe`, so the goals match.
`../teacher_safe` (the paper version and its 4-input models) is untouched.

## LiDAR: 261 beams picked by angle (for the real robot)

The real lidar is always NaN behind the robot (~136..224 deg) and has a different beam count per message,
so the policy now gets **261 beams, one per degree from -130 to +130 deg (right to left)**, picked by angle
(`env_utils.LIDAR_DEG`, `pick_deg`). Sim and real give the same beams. The collision check still uses
the front +-45 deg. `physics.clearance` uses the same L / F / R sectors as before (new indices).
`real_lidar.py`: the same conversion for the real `/scan` (rotate +90 deg, pick by angle, NaN -> 3.5 m, cap 3.5 m).
`check_lidar_beams.py`: with Gazebo up, checks the new beams equal the old ones inside +-90 deg.
Old 180-beam checkpoints do not load: retrain from scratch.

## Original description (teacher_safe)

Rough, non-flat terrain: episodes fail by **collision** (needs LiDAR) or by **tilt** (needs depth).
Step 1 is only to measure success rate. No ablation, probes or latent analysis yet.

| run | training | at test |
|---|---|---|
| `ppo` | plain PPO | policy alone |
| `ppo_aux` | PPO + aux loss z -> current clearance / roughness (MSE, shapes z) + risk head on detached z -> next-second worst values | policy alone |
| `ppo_aux_shield` | same model as `ppo_aux` (no extra training) | shield caps speed from z's prediction (next second) |
| `ppo_aux_shield_raw` | same model as `ppo_aux` | same shield, from the raw sensors at this step (baseline) |

## Files
- `physics.py`: the 2 quantities, per direction. `clearance` = 20th percentile of the LiDAR ranges in the
  left / front (±30°) / right sectors (m). `roughness` = left-right SD of depth in each lower-image row,
  averaged over rows, in the left / centre / right image thirds (m). Flat ground gives ~0.
  Aux loss targets = current values (train the encoder). Risk head targets = WORST value over the next 1 s
  (min clearance, max roughness) in the same episode, trained on detached z (never touches the encoder or PPO).
- `train.py`: PPO. For `ppo_aux`, after each rollout it runs 32 Adam steps on the encoder and the aux head.
  Saves the best checkpoint only: `models/best_<run>_s<seed>.zip`, plus `_head.pt` (head + `rough_max`).
- `shield.py`: `v <= (front - 0.45)/0.5` and `v <= 0.8 (1 - rough/rough_max)` (min 0.3 m/s); the smaller cap wins.
  `rough_max` = 95th percentile of centre roughness seen in training (future value for z, current for raw).
- `test.py`: the same 100 test goals and reset seeds for every model. Writes `results/episodes_<MAP>.csv` and
  `results/summary_<MAP>.csv` (success with 95% CI, collision, tilt, timeout, steps, shield interventions,
  paired McNemar p vs ppo and vs ppo_aux). `MAP=map2` makes new goals for a new world. `SHIELD=0` skips shields.
- `ZMAIN.py`: trains ppo and ppo_aux for seeds 0,1,2 (skipping finished runs), then runs the test.
- `env_*.py`, `nets_student.py`: same as teacher_phy (v_max 0.8, w_max 9.3, turn scaled by the wheel limit).

## Run (Gazebo up, from this folder)

    SEEDS=0,1,2,3,4 python3 ZMAIN.py                  # 2 runs x 5 seeds (as in teacher_safe), 200k steps, then test map1
    python3 ZMAIN.py                                  # 2 runs x 3 seeds, 200k steps, then test
    STEPS=100000 python3 ZMAIN.py                     # 100k steps instead
    MAP=map2 python3 test.py                          # test only, on another world (Gazebo with that world)
