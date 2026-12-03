"""The two physical quantities, computed from one clean observation (batched torch tensors).

clearance  front free space (m): 20th percentile of the LiDAR ranges within +-30 deg ahead.
           Small -> collision risk.
roughness  terrain variability (m): in the lower part of the depth image, the left-right SD of
           depth in each row, averaged over rows. Flat ground ~0 (each row is one distance),
           rocks / slopes / bumps -> large. Large -> tilt risk.
"""
import torch

LIDAR_MAX, DEPTH_MAX = 3.5, 5.0   # must match env_core (scan_range_max) and depth_image_norm
GROUND_ROWS = 0.55                 # use image rows below 55% of the height (the ground ahead)


def clearance(lidar):
    """lidar: (B, 180) in [-1, 1], index 0 = straight ahead, left first -> (B,) metres."""
    x = (lidar + 1.0) * LIDAR_MAX / 2
    return torch.cat((x[:, :30], x[:, -30:]), 1).quantile(0.2, dim=1)


def roughness(depth):
    """depth: (B, 1, H, W) in [-1, 1] -> (B,) metres, NaN if almost no valid ground pixels."""
    z = (depth[:, 0, int(GROUND_ROWS * depth.shape[2]):] + 1.0) * DEPTH_MAX / 2
    ok = ((z > 0.25) & (z < 0.96 * DEPTH_MAX)).float()          # drop invalid / max-range pixels
    n = ok.sum(2)                                                # valid pixels per row
    mean = (z * ok).sum(2) / n.clamp_min(1)
    sd = (((z - mean[..., None]) ** 2 * ok).sum(2) / n.clamp_min(1)).sqrt()
    good = (n >= 10).float()                                     # rows with enough pixels
    rows = good.sum(1)
    r = (sd * good).sum(1) / rows.clamp_min(1)
    return torch.where(rows >= 3, r, torch.full_like(r, float("nan")))


def targets(obs):
    """(B, 2) = [clearance, roughness] in metres."""
    return torch.stack([clearance(obs["lidar"]), roughness(obs["depth"])], 1)
