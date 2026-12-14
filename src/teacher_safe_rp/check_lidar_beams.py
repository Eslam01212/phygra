#!/usr/bin/env python3
"""Run once with Gazebo up: grabs one sim /scan and checks that, inside +-90 deg, the new angle-based
selection gives exactly the beams of the old index-based code (scan[:90] + scan[-90:]),
and that the front +-45 deg collision beams are identical.

    python3 check_lidar_beams.py
"""
import os
os.environ["ROS_DOMAIN_ID"] = "1"                       # same as train.py / test.py, whatever the shell has
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import time
import numpy as np, rclpy
from sensor_msgs.msg import LaserScan
from env_utils import FRONT90_DEG, LIDAR_DEG, pick_deg, scan_angles

rclpy.init()
node = rclpy.create_node("check_lidar_beams")
got = []
node.create_subscription(LaserScan, "/scan", got.append, 10)
print("waiting for /scan on ROS_DOMAIN_ID=1 ...", flush=True)
t0 = time.time()
while not got:
    rclpy.spin_once(node, timeout_sec=0.5)
    if time.time() - t0 > 15:
        raise SystemExit("no /scan in 15 s on ROS_DOMAIN_ID=1: is Gazebo up from gz.sh?")
msg = got[0]
n = len(msg.ranges)
print(f"sim scan: {n} beams, angle_min {np.degrees(msg.angle_min):.3f} deg, "
      f"increment {np.degrees(msg.angle_increment):.4f} deg")

idx = np.arange(n)                                   # pick indices, so equal ranges can't hide a mismatch
ang = scan_angles(msg)
old = np.concatenate((idx[:90], idx[-90:]))          # old order: 0..89 deg, then -90..-1 deg
old_by_deg = dict(zip(list(range(0, 90)) + list(range(-90, 0)), old))
new = dict(zip(LIDAR_DEG.astype(int), pick_deg(idx, ang, LIDAR_DEG)))
bad = [d for d in range(-90, 90) if old_by_deg[d] != new[d]]
f_old = np.concatenate((idx[:45], idx[-45:]))
f_new = pick_deg(idx, ang, FRONT90_DEG)
print(f"inside +-90 deg: {180 - len(bad)}/180 beams identical" + (f", differ at {bad[:10]} deg" if bad else ""))
print(f"front +-45 collision beams identical: {sorted(f_old) == sorted(f_new)}")
node.destroy_node()
rclpy.shutdown()
