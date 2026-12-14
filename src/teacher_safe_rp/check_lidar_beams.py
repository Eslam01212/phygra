#!/usr/bin/env python3
"""Run once with Gazebo up: grabs one sim /scan and checks the angle-based beam selection.

PASS if every one of the 261 policy beams (and the 90 front collision beams) is the beam nearest its
wanted angle, i.e. within half a beam spacing, with no beam used twice. Also shows how far the old
index-based code (scan[:90] + scan[-90:], which assumed exactly 1 deg per beam) was from those angles.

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

inc = np.degrees(msg.angle_increment)
idx = np.arange(n)
ang = scan_angles(msg)
wrap = lambda a: (a + 180.0) % 360.0 - 180.0
ok = True
for name, degs in (("policy -130..+130", LIDAR_DEG), ("front +-45 collision", FRONT90_DEG)):
    pick = pick_deg(idx, ang, degs)
    err = np.abs(wrap(np.degrees(ang[pick]) - degs))
    good = err.max() <= inc / 2 + 1e-6 and len(set(pick)) == len(degs)
    ok &= good
    print(f"{name}: {len(degs)} beams, max angle error {err.max():.3f} deg, "
          f"unique {len(set(pick))}/{len(degs)} -> {'OK' if good else 'FAIL'}")
old_deg = np.array(list(range(0, 90)) + list(range(-90, 0)), float)
old_idx = np.concatenate((idx[:90], idx[-90:]))
old_err = np.abs(wrap(np.degrees(ang[old_idx]) - old_deg))
new_idx = pick_deg(idx, ang, old_deg)
same = int((new_idx == old_idx).sum())
print(f"old index code inside +-90 deg: max angle error {old_err.max():.3f} deg; "
      f"{same}/180 beams same as new, the rest moved by {int(np.abs(new_idx - old_idx).max())} beam")
print("PASS" if ok else "FAIL")
node.destroy_node()
rclpy.shutdown()
