"""Safety shield that reads free space from the policy's own embedding z.

A linear probe maps z -> front clearance (m). Before each step the shield caps the
commanded forward speed so that HORIZON seconds of travel still fit inside the
predicted free space (minus the collision distance and a margin). Turning is untouched.
"""
import numpy as np
import torch
from physics_aux import clearance

V_MAX = 0.8      # m/s, must match env_core.v_max
SAFE = 0.3       # m, env collision distance (env_core.safe)
MARGIN = 0.15    # m, extra buffer
HORIZON = 0.5    # s of travel that must fit in the free space


@torch.no_grad()
def embed(model, obs):
    """z for one observation dict (numpy) -> (64,) numpy."""
    x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
    return model.policy.features_extractor(x)[0].cpu().numpy()


@torch.no_grad()
def front_clearance(obs):
    """True front clearance (m) from the clean LiDAR (for fitting and for the raw-LiDAR shield)."""
    return float(clearance(torch.as_tensor(obs["lidar"][None]))[0, 1])


def fit_probe(Z, y, lam=10.0):
    """Ridge regression z -> y. Returns a small dict that predict() uses."""
    mu, sd = Z.mean(0), Z.std(0) + 1e-5
    X = np.c_[(Z - mu) / sd, np.ones(len(Z))]
    reg = lam * np.eye(X.shape[1]); reg[-1, -1] = 0
    return {"mu": mu, "sd": sd, "w": np.linalg.solve(X.T @ X + reg, X.T @ y)}


def predict(probe, z):
    return float(np.r_[(z - probe["mu"]) / probe["sd"], 1.0] @ probe["w"])


def shield(action, front):
    """Cap forward speed given front free space (m). Returns (action, intervened)."""
    a = np.array(action, np.float32)
    v = V_MAX * (a[0] + 1) / 2
    v_allowed = max(0.0, (front - SAFE - MARGIN) / HORIZON)
    if v <= v_allowed:
        return a, False
    a[0] = 2 * v_allowed / V_MAX - 1
    return a, True
