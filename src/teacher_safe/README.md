# teacher_safe: PPO + clearance / roughness aux losses + safety shield

Rough, non-flat terrain: episodes fail by **collision** (needs LiDAR) or by **tilt** (needs depth).
Step 1 is only to measure success rate. No ablation, probes or latent analysis yet.

| run | training | at test |
|---|---|---|
| `ppo` | plain PPO | policy alone |
| `ppo_aux` | PPO + aux head z -> [clearance, roughness] (MSE) | policy alone |
| `ppo_aux_shield` | same model as `ppo_aux` (no extra training) | shield caps speed from z |

## Files
- `physics.py`: the 2 quantities. `clearance` = 20th percentile of the LiDAR ranges within ±30° ahead (m).
  `roughness` = left-right SD of depth in each lower-image row, averaged over rows (m). Flat ground gives ~0.
- `train.py`: PPO. For `ppo_aux`, after each rollout it runs 32 Adam steps on the encoder and the aux head.
  Saves the best checkpoint only: `models/best_<run>_s<seed>.zip`, plus `_head.pt` (head + `rough_max`).
- `shield.py`: `v <= (front - 0.45)/0.5` and `v <= 0.8 (1 - rough/rough_max)` (min 0.1 m/s); the smaller cap wins.
  `rough_max` = 95th percentile of roughness seen in training.
- `test.py`: the same 100 test goals and reset seeds for every model. Writes `results/episodes.csv` and `results/summary.csv`
  (success with 95% CI, collision, tilt, timeout, steps, shield interventions).
- `ZMAIN.py`: trains ppo and ppo_aux for seeds 0,1,2 (skipping finished runs), then runs the test.
- `env_*.py`, `nets_student.py`: same as teacher_phy (v_max 0.8, w_max 9.3, turn scaled by the wheel limit).

## Run (Gazebo up, from this folder)

    rm -f models/best_*                               # start clean
    python3 ZMAIN.py                                  # 2 runs x 3 seeds, 200k steps, then test
    STEPS=100000 python3 ZMAIN.py                     # 100k steps instead
