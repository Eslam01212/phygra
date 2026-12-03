# teacher_phy: physics-grounded PPO policy + safety shield

**Problem.** A plain PPO navigation policy is a black box: its embedding z cannot be read,
so a collision is only noticed after it happens. **Idea.** Train PPO with a physical
auxiliary loss so z encodes clearance, ego-motion, time and depth spread. Then a tiny probe
can read "free space ahead" from z, and a **safety shield** caps forward speed before a crash.

| File | What it does |
| --- | --- |
| `physics_aux.py` | 4 physical quantities (SE(2) from odometry, LiDAR clearance, time, depth SD) and the loss that makes z's distance table match the physical one. Terms are auto-balanced from the first rollout. |
| `train_teacher_phy.py` | PPO on clean obs + the auxiliary loss. Keeps only `models/best_<variant>_s<seed>.zip`. |
| `shield.py` | Probe z → front clearance, and the speed cap. |
| `test_teacher_phy.py` | Same goals and reset seeds for every model; arms `plain`, `shield_z`, `shield_lidar`; physics validation of z. |
| `ZMAIN.py` | All variants × seeds, then the test. |
| `check_determinism.py` | Does Gazebo itself repeat? Same seed + same actions twice. |
| `env_*.py`, `nets_student.py` | Environment and network (robot speeds: v_max 0.8 m/s, w_max 5.6 rad/s). |

Variants (weights for motion, clearance, time, depth): `none` (plain PPO), `all` (1,1,1,1),
`no_motion`, `no_clearance`, `no_temporal`, `no_depth` (that one set to 0).

## Run (Gazebo up, from this folder)

    rm -f models/best_*                     # start clean (finished runs are otherwise skipped)
    python3 check_determinism.py            # once: is Gazebo repeatable on this machine?
    python3 ZMAIN.py                        # 6 variants x seeds 0,1,2, 200k steps, then test
    SEEDS=0 STEPS=20000 N_TEST=20 python3 ZMAIN.py   # quick first pass

## Results

- `results/summary.csv`: per variant and arm: success (95% CI), collision, timeout, SPL,
  shield interventions, McNemar p for collisions vs the same policy without shield, and
  for success vs plain PPO.
- `results/physics.csv`: per model: probe R² and RSA for each quantity on one common pool,
  and the shield probe's front-clearance error (m).

**The claim holds if** `all` + `shield_z` has clearly fewer collisions than `all` + `plain`
at about the same success, `none` + `shield_z` does not (its z can't predict clearance),
and `shield_lidar` shows the upper bound. Leave-one-out variants show which quantities the
shield needs.

## Reproducibility

CPU, one thread, deterministic torch kernels, fixed seeds for PPO, env, goals and window
sampling (`PHY_DEVICE=cuda` trades this for speed). Same seed ⇒ identical weights *if
Gazebo itself repeats*; check that with `check_determinism.py`.
