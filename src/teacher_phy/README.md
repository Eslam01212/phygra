# teacher_phy: PPO Teacher with a physical auxiliary loss

Plain PPO on clean observations (same Teacher network as `../teacher`, no contrastive
pretraining, no corruption). After every rollout, an auxiliary loss makes the encoder's
latent relations match the 4-term physical graph PHyGRA uses: SE(2) motion (from
odometry pose, `/odom_fused`), LiDAR clearance, temporal adjacency, depth SD.

| Variant | Weights (motion, clearance, temporal, depth) |
| --- | --- |
| none | no auxiliary loss |
| all | 1, 1, 1, 1 |
| no_motion / no_clearance / no_temporal / no_depth | that one set to 0 |

Run (Gazebo up via `./gz.sh`, from this folder):

    python3 ZMAIN.py                        # 6 variants x seeds 0,1,2, 200k steps each
    SEEDS=0 STEPS=50000 python3 ZMAIN.py    # quick first pass

Finished runs are skipped, so ZMAIN can be restarted. Only `models/best_<variant>_s<seed>.zip`
is kept (overwritten when validation success on 40 goals improves). The final test uses 200
separate goals with fixed reset seeds for every model, and writes `results/summary.csv`:
success (95% CI), collision, timeout, SPL, McNemar p vs `none` and vs `all`, and physics
probes/RSA computed on one common pool of transitions.
