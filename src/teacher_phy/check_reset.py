#!/usr/bin/env python3
"""Where does the robot really start after reset(seed=0)? Runs 3 resets with the same seed.

    cp check_reset.py ~/.../src/teacher_phy/ && python3 check_reset.py

Prints, per reset: the pose the env asked for (rng), the pose /odom_fused reports,
the true Gazebo pose, and the min front LiDAR. All 3 rows should be identical.
"""
import os
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import subprocess
import numpy as np
from env_teacher import RosNavEnv

env = RosNavEnv(use_corruption=False)
c = env.core
try:
    for i in range(3):
        rng = np.random.RandomState(0)                 # same draws reset() will make
        while True:
            x, y = rng.uniform(-9, 9, 2)
            if c.is_safe_position(np.array([x, y]), 0.8):
                break
        yaw = rng.uniform(-np.pi, np.pi)
        obs, _ = env.reset(seed=0, options={"goal": np.array([3.0, 3.0], np.float32)})
        true = subprocess.run(["gz", "model", "-m", c.robot_name, "-p"],
                              capture_output=True, text=True).stdout.split()
        print(f"reset {i}: asked ({x:6.2f},{y:6.2f},{yaw:5.2f})  "
              f"odom ({c.x:6.2f},{c.y:6.2f},{c.yaw:5.2f})  "
              f"gazebo ({' '.join(true[:2])} yaw {true[5] if len(true) > 5 else '?'})  "
              f"lidar min {float(np.min(obs['lidar'])):.3f}  goal ({c.goal_x:.2f},{c.goal_y:.2f})")
finally:
    env.close()
