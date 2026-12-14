"""Real robot: turn one /scan message (frame base_lidar_link) into the same LiDAR input as training.

The real lidar's zero is rotated: robot angle = lidar angle + 90 deg. Its beam count changes per message
(494-505, ~0.72 deg), and the rear (~136..224 deg) is always NaN, so beams are picked by ANGLE:
the beam nearest each whole degree in -130..+130 (env_utils.LIDAR_DEG, right to left, as in training).
NaN / inf -> 3.5 m and every range is capped at 3.5 m (the sim range).

Use in the deployment node:

    from real_lidar import real_scan_obs
    lidar, min_scan = real_scan_obs(scan_msg)   # lidar -> obs["lidar"], min_scan = front +-45 deg (m)
"""
import math
import numpy as np
from env_utils import FRONT90_DEG, LIDAR_DEG, lidar_full_norm, pick_deg, scan_angles

LIDAR_MAX = 3.5                     # m, sim scan_range_max
LIDAR_TO_ROBOT = math.radians(90)   # robot angle = lidar angle + 90 deg


def real_scan_obs(msg, offset=LIDAR_TO_ROBOT, rmax=LIDAR_MAX):
    """Returns (lidar (261,) float32 in [-1, 1], min_scan in m over the front +-45 deg)."""
    x = np.asarray(msg.ranges, np.float32)
    x[~np.isfinite(x)] = rmax
    x = np.clip(x, 0.0, rmax)
    ang = scan_angles(msg, offset)
    lidar = lidar_full_norm(pick_deg(x, ang, LIDAR_DEG), len(LIDAR_DEG), 0.0, rmax)
    min_scan = float(pick_deg(x, ang, FRONT90_DEG).min())
    return np.clip(lidar, -1, 1).astype(np.float32), min_scan
