#!/usr/bin/env python3
"""Is the Gazebo env itself repeatable? Runs the same seed + same actions twice and compares.

    python3 check_determinism.py            # 2 runs x 100 steps

If observations already differ here, no Python seed can make training curves identical:
the difference comes from Gazebo/ROS timing, not from PPO.
"""
import os
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np
from env_teacher import RosNavEnv

STEPS = 100


def rollout(env):
    actions = np.random.RandomState(0).uniform(-1, 1, (STEPS, 2)).astype(np.float32)
    obs, _ = env.reset(seed=0, options={"goal": np.array([3.0, 3.0], np.float32)})
    c, clock = env.core, env.core.node.get_clock
    out = {"lidar": [obs["lidar"]], "prop": [obs["prop"]], "pose": [(c.x, c.y, c.yaw)], "dt": []}
    for a in actions:
        t0 = clock().now().nanoseconds
        obs, _, done, trunc, _ = env.step(a)
        out["dt"].append((clock().now().nanoseconds - t0) / 1e9)
        out["lidar"].append(obs["lidar"]); out["prop"].append(obs["prop"]); out["pose"].append((c.x, c.y, c.yaw))
        if done or trunc:
            break
    return {k: np.array(v) for k, v in out.items()}


env = RosNavEnv(use_corruption=False)
try:
    a, b = rollout(env), rollout(env)
finally:
    env.close()
n = min(len(a["pose"]), len(b["pose"]))
for k in ("pose", "lidar", "prop"):
    d = np.abs(a[k][:n] - b[k][:n]).reshape(n, -1).max(1)
    first = int(np.argmax(d > 1e-4)) if (d > 1e-4).any() else None
    print(f"{k:>5}: max diff {d.max():.4f}, first step that differs: {first}")
print(f"sim time per step: target 0.100 s, run1 {a['dt'].mean():.3f}±{a['dt'].std():.3f}, "
      f"run2 {b['dt'].mean():.3f}±{b['dt'].std():.3f}")
print(f"final position gap after {n - 1} steps: {np.hypot(*(a['pose'][n-1, :2] - b['pose'][n-1, :2])):.3f} m")
