"""Physical quantities and the physical auxiliary loss.

Nodes are transitions (o_t -> o_t+1). Four physical distance tables (24 x 24):
  0 motion     SE(2) ego-motion from odometry pose
  1 clearance  LiDAR left/front/right free space at t and t+1
  2 temporal   time difference
  3 depth      SD of valid lower-image depth at t and t+1
The loss makes the encoder's latent distance table match their weighted sum.
"""
import numpy as np
import torch

DT = 0.1           # env step (s)
LIDAR_MAX = 3.5    # m, LiDAR normalisation in env_utils
DEPTH_MAX = 5.0    # m, depth normalisation in env_utils
MOTION_UNIT = (0.08, 0.08, 0.93)  # max step: v_max*DT, v_max*DT, w_max*DT (0.8 m/s, 5.6 rad/s)


# ---------- physical quantities (all from clean obs + odometry) ----------
def clearance(lidar):
    """[left, front, right] 20th-percentile range (m). Front-180 scan, normalised to [-1, 1]."""
    x = (lidar + 1.0) * LIDAR_MAX / 2
    front = torch.cat((x[:, :30], x[:, 150:]), 1)
    return torch.stack([s.quantile(.2, dim=1) for s in (x[:, 30:90], front, x[:, 90:150])], 1)


def depth_sd(depth):
    """SD (m) of valid depth in the lower 45% of the image; NaN if < 30 valid pixels."""
    z = (depth[:, 0, int(.55 * depth.shape[2]):] + 1.0) * DEPTH_MAX / 2
    ok = ((z > .25) & (z < .96 * DEPTH_MAX)).float()
    n = ok.sum((1, 2))
    mean = (z * ok).sum((1, 2)) / n.clamp_min(1)
    sd = (((z - mean[:, None, None]) ** 2 * ok).sum((1, 2)) / n.clamp_min(1)).sqrt()
    return torch.where(n >= 30, sd, torch.full_like(sd, float("nan")))


def se2(p0, p1):
    """Odometry poses (x, y, yaw) -> motion of p1 in the frame of p0: (dx, dy, dyaw)."""
    dx, dy = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    c, s = torch.cos(p0[:, 2]), torch.sin(p0[:, 2])
    dth = torch.atan2(torch.sin(p1[:, 2] - p0[:, 2]), torch.cos(p1[:, 2] - p0[:, 2]))
    return torch.stack((c * dx + s * dy, -s * dx + c * dy, dth), 1)


# ---------- distance tables ----------
def terms(o0, o1, p0, p1, t):
    """The 4 raw physical distance tables for one window (list of N x N tensors)."""
    move = se2(p0, p1) / p0.new_tensor(MOTION_UNIT)  # so metres and radians are comparable
    clear = torch.cat((clearance(o0["lidar"]), clearance(o1["lidar"])), 1)
    r = torch.stack((depth_sd(o0["depth"]), depth_sd(o1["depth"])), 1)
    ok = torch.isfinite(r).all(1)
    r = torch.nan_to_num(r)
    return [torch.cdist(move, move),
            torch.cdist(clear, clear),
            (t[:, None] - t[None]).abs(),
            torch.cdist(r, r) * (ok[:, None] & ok[None])]


def term_scale(window_terms):
    """Mean size of each term over many windows. Dividing by it gives each quantity
    an equal say when its weight is 1 (computed once per run, from the first rollout)."""
    return [max(float(np.mean([w[k].mean().item() for w in window_terms])), 1e-6) for k in range(4)]


def _median_norm(d):
    pos = d[d > 1e-7]
    return d / pos.median().clamp_min(1e-3) if pos.numel() else d


def physical_graph(T, w, scale):
    """Weighted, balanced sum of the 4 tables, median-normalised (unit-free)."""
    return _median_norm(sum(w[k] / scale[k] * T[k] for k in range(4)))


def latent_graph(z0, z1):
    """Latent relations between transitions (same form as PHyGRA's transfer loss)."""
    return _median_norm(.25 * torch.cdist(z0, z0) + .25 * torch.cdist(z1, z1)
                        + .5 * torch.cdist(z1 - z0, z1 - z0))


def aux_loss(encoder, o0, o1, p0, p1, t, w, scale):
    """Mean squared mismatch between latent and physical distance tables for one window."""
    with torch.no_grad():
        target = physical_graph(terms(o0, o1, p0, p1, t), w, scale)
    return ((latent_graph(encoder(o0), encoder(o1)) - target) ** 2).mean()


def windows(starts, size=24):
    """Index windows of `size` consecutive valid transitions.
    starts[t] = 1 if obs t begins an episode; transition t is valid if starts[t+1] == 0."""
    valid = np.r_[starts[1:] == 0, False]
    out, run = [], []
    for i, v in enumerate(valid):
        if v:
            run.append(i)
        else:
            out += [run[j:j + size] for j in range(0, len(run) - size + 1, size)]
            run = []
    return [np.asarray(w) for w in out]
