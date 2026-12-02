"""Physical auxiliary loss for the PPO Teacher encoder.

Nodes are transitions (o_t, o_t+1). The physical graph uses the same four
terms as PHyGRA (SE(2) motion, LiDAR clearance, temporal adjacency, depth
variability). The loss makes the Teacher's latent relational geometry match
it, so GW alignment later has physically meaningful targets.
"""
import numpy as np
import torch

DT = 0.1  # env_core step
# Typical (mean) size of each term over 388 clean 24-step windows (motion, clearance,
# time, depth SD). Dividing by these gives each quantity an equal say when w = 1.
TERM_SCALE = (0.105, 0.459, 0.347, 1.428)


def clearance(lidar):
    """[left, front, right] 20th-percentile range (m). Front-180 scan, normalised."""
    x = (lidar + 1.0) * 1.75
    front = torch.cat((x[:, :30], x[:, 150:]), 1)
    return torch.stack([s.quantile(.2, dim=1) for s in (x[:, 30:90], front, x[:, 90:150])], 1)


def depth_sd(depth):
    """SD of valid lower-image depth (m); NaN if < 30 valid pixels."""
    z = (depth[:, 0, int(.55 * depth.shape[2]):] + 1.0) * 2.5
    ok = ((z > .25) & (z < 4.8)).float()
    n = ok.sum((1, 2))
    mean = (z * ok).sum((1, 2)) / n.clamp_min(1)
    sd = (((z - mean[:, None, None]) ** 2 * ok).sum((1, 2)) / n.clamp_min(1)).sqrt()
    return torch.where(n >= 30, sd, torch.full_like(sd, float("nan")))


def se2(p0, p1):
    """Odometry poses (x, y, yaw) -> motion of p1 in the frame of p0 (dx, dy, dyaw)."""
    dx, dy = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    c, s = torch.cos(p0[:, 2]), torch.sin(p0[:, 2])
    dth = torch.atan2(torch.sin(p1[:, 2] - p0[:, 2]), torch.cos(p1[:, 2] - p0[:, 2]))
    return torch.stack((c * dx + s * dy, -s * dx + c * dy, dth), 1)


def _median_norm(d):
    pos = d[d > 1e-7]
    return d / pos.median().clamp_min(1e-3) if pos.numel() else d


def physical_graph(o0, o1, p0, p1, t, w):
    """Within-window physical distance matrix, 4 weighted terms (w = 4 weights)."""
    move = se2(p0, p1) / p0.new_tensor([.2, .2, .25])  # same scale as phygra.py (0.1 s steps)
    clear = torch.cat((clearance(o0["lidar"]), clearance(o1["lidar"])), 1)
    r = torch.stack((depth_sd(o0["depth"]), depth_sd(o1["depth"])), 1)
    ok = torch.isfinite(r).all(1)
    r = torch.nan_to_num(r) / .05
    s = TERM_SCALE
    d = (w[0] / s[0] * torch.cdist(move, move) / 3 ** .5
         + w[1] / s[1] * torch.cdist(clear, clear) / 6 ** .5
         + w[2] / s[2] * (t[:, None] - t[None]).abs() / (t.max() - t.min()).clamp_min(1e-3)
         + w[3] / s[3] * torch.cdist(r, r) / 2 ** .5 * (ok[:, None] & ok[None]))
    return _median_norm(d)


def latent_graph(z0, z1):
    """Same latent relations PHyGRA's transfer loss uses."""
    return _median_norm(.25 * torch.cdist(z0, z0) + .25 * torch.cdist(z1, z1)
                        + .5 * torch.cdist(z1 - z0, z1 - z0))


def aux_loss(encoder, o0, o1, p0, p1, t, w):
    """Squared mismatch between latent and physical graphs for one window."""
    with torch.no_grad():
        target = physical_graph(o0, o1, p0, p1, t, w)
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
