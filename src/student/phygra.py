"""PHyGRA: unpaired physics-graph matching and relational latent loss.

Each graph node is a short navigation transition. Only *within-domain*
relations are compared. No paired states, adversary, KL or PPO gradients.
"""
import numpy as np
import torch


def roughness(depth):
    """Depth variability proxy: SD of valid lower-image depth pixels (metres).

    No camera intrinsics needed. This is NOT calibrated terrain roughness:
    perspective and obstacles also produce depth variation.
    """
    z = (np.asarray(depth, np.float32).squeeze() + 1.0) * 2.5
    z = z[int(.55 * z.shape[0]):]  # lower 45%, where ground is more likely
    valid = z[np.isfinite(z) & (z > .25) & (z < 4.8)]
    return float(valid.std()) if valid.size >= 30 else np.nan


def clearance(lidar):
    """Robust [left,front,right] clearance, metres, from front-180 array.
    Original ROS ordering: angles [0..+89, -90..-1] degrees.
    """
    x = (np.asarray(lidar, np.float32) + 1.0) * 1.75
    sectors = (x[30:90], np.r_[x[:30], x[150:180]], x[90:150])
    return np.array([np.percentile(a, 20) for a in sectors], np.float32)


def physics(o0, o1, pose0, pose1, dt):
    """Transition descriptor: SE2(3), LiDAR sectors(6), depth-SD(2), dt(1).
    pose=(x,y,yaw); motion is scaled to a 0.1-second equivalent to compare
    trajectories with different sampling rates (constant-velocity assumption).
    """
    x0, y0, th0 = pose0
    x1, y1, th1 = pose1
    dx, dy = x1-x0, y1-y0
    move = np.array([np.cos(th0)*dx+np.sin(th0)*dy,
                     -np.sin(th0)*dx+np.cos(th0)*dy,
                     np.arctan2(np.sin(th1-th0), np.cos(th1-th0))], np.float32)
    move *= .1 / max(float(dt), 1e-3)
    return np.r_[move, clearance(o0['lidar']), clearance(o1['lidar']),
                 roughness(o0['depth']),
                 roughness(o1['depth']), dt].astype(np.float32)


def graph(features, times, weights=(1., 1., 1., 1.)):
    """One within-domain graph distance matrix; 4 interpretable terms.
    Distinct graphs NEVER share data while computing these distances.
    """
    x = torch.as_tensor(features, dtype=torch.float32)
    t = torch.as_tensor(times, dtype=torch.float32)
    move = torch.cdist(x[:, :3]/x.new_tensor([.2, .2, .25]),
                       x[:, :3]/x.new_tensor([.2, .2, .25])) / np.sqrt(3)
    clear = torch.cdist(x[:, 3:9], x[:, 3:9]) / np.sqrt(6)
    tr = torch.abs(t[:, None]-t[None, :])
    tr = tr / tr.max().clamp_min(1e-3)
    r = x[:, 9:11]
    valid = torch.isfinite(r).all(dim=1)
    r = torch.nan_to_num(r, nan=0.)
    terrain = torch.cdist(r/.05, r/.05) / np.sqrt(2)
    terrain *= (valid[:, None] & valid[None, :])
    d = (weights[0]*move + weights[1]*clear +
         weights[2]*tr + weights[3]*terrain)
    positive = d[d > 1e-7]
    return d / positive.median().clamp_min(.01) if positive.numel() else d


@torch.no_grad()
def coupling(dt, ds, epsilon=.08, outer=12, inner=30):
    """Entropic Gromov-Wasserstein soft graph correspondence, no POT needed.
    dt and ds are within-domain physical distance matrices, not cross-domain.
    """
    dt, ds = dt.detach(), ds.detach()
    n, m = dt.size(0), ds.size(0)
    a, b = dt.new_full((n,), 1/n), ds.new_full((m,), 1/m)
    p = a[:, None]*b[None, :]
    for _ in range(outer):
        cost = ((dt*dt) @ a)[:, None] + ((ds*ds) @ b)[None, :] - 2*dt@p@ds.T
        logk = -cost/epsilon
        u, v = torch.zeros_like(a), torch.zeros_like(b)
        for _ in range(inner):
            u = torch.log(a)-torch.logsumexp(logk+v[None, :], dim=1)
            v = torch.log(b)-torch.logsumexp(logk+u[:, None], dim=0)
        p = torch.exp(logk+u[:, None]+v[None, :])
    return p


def latent_relations(z0, z1):
    """Relational geometry of transition starts, ends, and latent dynamics."""
    scale = z0.shape[1]**.5
    return (.25*torch.cdist(z0, z0) + .25*torch.cdist(z1, z1) +
            .50*torch.cdist(z1-z0, z1-z0)) / scale


def transfer_loss(zt0, zt1, zs0, zs1, p):
    """Relational GW loss with physically obtained, detached coupling.
    No individual Teacher latent is a target for a Student observation.
    """
    a, b = p.sum(1), p.sum(0)
    dt = latent_relations(zt0, zt1).detach()
    ds = latent_relations(zs0, zs1)
    loss = ((dt**2 * (a[:, None]*a[None, :])).sum() +
            (ds**2 * (b[:, None]*b[None, :])).sum() -
            2*(dt * (p @ ds @ p.T)).sum())
    # Preserve transition magnitude, which prevents weak temporal dynamics.
    amp_t = (zt1-zt0).norm(dim=1).detach()/zt0.shape[1]**.5
    amp_s = (zs1-zs0).norm(dim=1)/zs0.shape[1]**.5
    target = (p.T @ amp_t)/b.clamp_min(1e-8)
    return loss.clamp_min(0) + .2*((amp_s-target)**2).mean()
