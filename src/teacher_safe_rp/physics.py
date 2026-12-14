"""The two physical quantities, per direction, computed from one clean observation (batched tensors).

clearance  free space (m) in 3 LiDAR sectors: left (30..90 deg), front (+-30 deg), right (-30..-90 deg).
           20th percentile of the ranges in each sector. Small -> collision risk.
roughness  terrain variability (m) in 3 depth-image columns: left, centre, right.
           Lower part of the image; left-right SD of depth in each row, averaged over rows.
           Flat ground ~0 (each row is one distance), rocks / slopes / bumps -> large. Large -> tilt risk.

future()   turns the per-step values into the WORST value over the next HORIZON steps of the same
           episode (min clearance, max roughness). This is what the aux head learns to predict.
"""
import warnings
import numpy as np
import torch

LIDAR_MAX, DEPTH_MAX = 3.5, 5.0   # must match env_core (scan_range_max) and depth_image_norm
GROUND_ROWS = 0.55                 # use image rows below 55% of the height (the ground ahead)
HORIZON = 10                       # steps (10 x 0.1 s = 1 s ahead)
NAMES = ["clr_left", "clr_front", "clr_right", "rough_left", "rough_centre", "rough_right"]
FRONT, CENTRE = 1, 4               # columns the shield uses


def clearance(lidar):
    """lidar: (B, 261) in [-1, 1], index i = (i - 130) deg, right to left (env_utils.LIDAR_DEG)
    -> (B, 3) metres [L, F, R]. Same beams as before: left 30..89, front -30..29, right -90..-31 deg."""
    x = (lidar + 1.0) * LIDAR_MAX / 2
    sectors = (x[:, 160:220], x[:, 100:160], x[:, 40:100])
    return torch.stack([s.quantile(0.2, dim=1) for s in sectors], 1)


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


def future(y, starts, horizon=HORIZON):
    """y: (N, 6) per-step values of consecutive steps, starts: (N,) 1 where a new episode begins.
    Returns (N, 6): worst value over steps t..t+horizon that stay in the same episode."""
    y = np.asarray(y, np.float64)
    out, n = y.copy(), len(y)
    warnings.filterwarnings("ignore", "All-NaN slice")
    for t in range(n):
        j = t + 1
        while j < n and j <= t + horizon and not starts[j]:
            j += 1
        out[t, :3] = np.nanmin(y[t:j, :3], 0)      # clearance: closest obstacle soon
        out[t, 3:] = np.nanmax(y[t:j, 3:], 0)      # roughness: roughest ground soon
    return out
