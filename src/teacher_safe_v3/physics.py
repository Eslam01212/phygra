"""v3 physical quantities, computed from one clean observation (batched tensors) plus the IMU (training only).

clearance  free space (m) in 3 LiDAR sectors that match the env's collision rule:
           front = the collision cone (obs indices 0..44 and 135..179, the same beams as env_core front_90),
           left  = indices 45..89, right = indices 90..134.  MINIMUM range in each sector.
           v1/v2 used the 20th percentile over +-30 deg: a pole or a box corner that fills fewer than ~18 beams
           did not show up at all, and beams at 30..45 deg end the episode but were not in "front".
roughness  terrain variability (m) in 3 depth-image columns: left, centre, right (unchanged from v1/v2).
           Lower part of the image; left-right SD of depth in each row, averaged over rows. Flat ground ~0.
tilt       |roll|, |pitch| (rad) from the IMU after each action. NOT in the observation: privileged target.
           Roughness cannot see a straight uphill / downhill slope (every image row stays one distance),
           and tilt > 30 deg is the most common failure of plain ppo (19-33% of test episodes).

future()   worst value over the next HORIZON steps of the same episode (min clearance, max roughness / tilt).
"""
import warnings
import numpy as np
import torch

LIDAR_MAX, DEPTH_MAX = 3.5, 5.0   # must match env_core (scan_range_max) and depth_image_norm
GROUND_ROWS = 0.55                 # use image rows below 55% of the height (the ground ahead)
HORIZON = 10                       # steps (10 x 0.1 s = 1 s ahead)
NAMES = ["clr_left", "clr_front", "clr_right", "rough_left", "rough_centre", "rough_right"]   # from obs
TILT_NAMES = ["roll", "pitch"]                                                             # from IMU
FRONT, CENTRE = 1, 4               # columns the shield uses


def clearance(lidar):
    """lidar: (B, 180) in [-1, 1], index 0 = straight ahead, left first -> (B, 3) metres [L, F, R]."""
    x = (lidar + 1.0) * LIDAR_MAX / 2
    sectors = (x[:, 45:90], torch.cat((x[:, :45], x[:, 135:]), 1), x[:, 90:135])
    return torch.stack([s.min(dim=1).values for s in sectors], 1)


def _rough(z):
    """z: (B, rows, cols) metres -> (B,) mean over rows of the left-right SD; NaN if too few pixels."""
    ok = ((z > 0.25) & (z < 0.96 * DEPTH_MAX)).float()          # drop invalid / max-range pixels
    n = ok.sum(2)
    mean = (z * ok).sum(2) / n.clamp_min(1)
    sd = (((z - mean[..., None]) ** 2 * ok).sum(2) / n.clamp_min(1)).sqrt()
    good = (n >= 5).float()
    rows = good.sum(1)
    r = (sd * good).sum(1) / rows.clamp_min(1)
    return torch.where(rows >= 3, r, torch.full_like(r, float("nan")))


def roughness(depth):
    """depth: (B, 1, H, W) in [-1, 1] -> (B, 3) metres [left, centre, right]."""
    z = (depth[:, 0, int(GROUND_ROWS * depth.shape[2]):] + 1.0) * DEPTH_MAX / 2
    w = z.shape[2] // 3
    return torch.stack([_rough(z[..., :w]), _rough(z[..., w:2 * w]), _rough(z[..., 2 * w:])], 1)


def now(obs):
    """(B, 6) current [clearance L/F/R, roughness L/C/R] in metres."""
    return torch.cat([clearance(obs["lidar"]), roughness(obs["depth"])], 1)


def future(y, starts, horizon=HORIZON, n_min=3):
    """y: (N, K) per-step values of consecutive steps, starts: (N,) 1 where a new episode begins.
    Returns (N, K): worst value over steps t..t+horizon that stay in the same episode.
    The first n_min columns are 'smaller is worse' (clearance), the rest 'larger is worse'."""
    y = np.asarray(y, np.float64)
    out, n = y.copy(), len(y)
    warnings.filterwarnings("ignore", "All-NaN slice")
    for t in range(n):
        j = t + 1
        while j < n and j <= t + horizon and not starts[j]:
            j += 1
        out[t, :n_min] = np.nanmin(y[t:j, :n_min], 0)
        out[t, n_min:] = np.nanmax(y[t:j, n_min:], 0)
    return out
