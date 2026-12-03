#!/usr/bin/env python3
"""Same test as check_determinism.py, but Gazebo is stepped a fixed number of physics
iterations per env step (gz world -m N) instead of unpause -> wait -> pause.

    cp check_lockstep.py ~/.../src/teacher_phy/ && python3 check_lockstep.py
    PHYS_STEP=0.001 python3 check_lockstep.py     # your world's <max_step_size>

Mode "free" = current code, "lock" = fixed physics steps. If "lock" gives ~0 differences,
the fix is to use this stepping in env_core.py.
"""
import os
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import subprocess, time
import numpy as np
import rclpy
from env_teacher import RosNavEnv

STEPS = 100
PHYS_STEP = float(os.getenv("PHYS_STEP", "0.001"))


def lock(c):
    """Patch the core so physics only moves by an exact number of iterations."""
    def spin(sim_dt):
        time.sleep(0.02)                                  # let /cmd_vel reach the plugin
        start = c.node.get_clock().now().nanoseconds
        n = int(round(sim_dt / PHYS_STEP))
        subprocess.run(["gz", "world", "-m", str(n)], check=True)
        target = start + int(n * PHYS_STEP * 1e9) - 500_000
        while rclpy.ok() and c.node.get_clock().now().nanoseconds < target:
            rclpy.spin_once(c.node, timeout_sec=0.0005)
        t_end = time.time() + 0.03                       # collect the sensor msgs of this step
        while time.time() < t_end:
            rclpy.spin_once(c.node, timeout_sec=0.001)
    c._pause()
    c._unpause = lambda: None
    c._pause = lambda: None
    c._spin = spin
    c._advance = spin


def rollout(env):
    actions = np.random.RandomState(0).uniform(-1, 1, (STEPS, 2)).astype(np.float32)
    obs, _ = env.reset(seed=0, options={"goal": np.array([3.0, 3.0], np.float32)})
    c = env.core
    out = {"lidar": [obs["lidar"]], "prop": [obs["prop"]], "pose": [(c.x, c.y, c.yaw)]}
    for a in actions:
        obs, _, done, trunc, _ = env.step(a)
        out["lidar"].append(obs["lidar"]); out["prop"].append(obs["prop"]); out["pose"].append((c.x, c.y, c.yaw))
        if done or trunc:
            break
    return {k: np.array(v) for k, v in out.items()}


def compare(name, a, b):
    n = min(len(a["pose"]), len(b["pose"]))
    pa, pb = a["pose"][:n], b["pose"][:n]
    dyaw = np.abs(np.angle(np.exp(1j * (pa[:, 2] - pb[:, 2]))))      # wrap +-pi
    dxy = np.hypot(*(pa[:, :2] - pb[:, :2]).T)
    dl = np.abs(a["lidar"][:n] - b["lidar"][:n]).max(1)
    print(f"[{name}] position gap: step1 {dxy[1]:.4f} m, step10 {dxy[min(10, n-1)]:.4f} m, "
          f"final {dxy[-1]:.3f} m | max yaw gap {dyaw.max():.3f} rad | "
          f"median lidar gap {np.median(dl):.3f}")


env = RosNavEnv(use_corruption=False)
try:
    compare("free", rollout(env), rollout(env))
    lock(env.core)
    compare("lock", rollout(env), rollout(env))
finally:
    env.close()
