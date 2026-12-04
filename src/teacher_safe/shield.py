"""Safety shield: caps the forward speed from front clearance and centre roughness.
Turning is untouched (and is largest when v is small).

    obstacle close : v <= (front - SAFE - MARGIN) / T_STOP
    rough terrain  : v <= V_MAX * (1 - rough / rough_max), never below V_MIN
    the smaller cap wins

Two sources for (front, rough):
    read_z    the aux head's prediction from z: worst value over the NEXT second (ppo_aux_shield)
    read_raw  the sensors at this step (ppo_aux_shield_raw, the "why not use the sensors?" baseline)
"""
import numpy as np
import torch
from physics import now, FRONT, CENTRE

V_MAX = 0.8      # m/s, must match env_core.v_max
V_MIN = 0.3      # m/s, slowest speed the roughness cap allows (keeps momentum to climb)
SAFE = 0.3       # m, env collision distance (env_core.safe)
MARGIN = 0.15    # m, extra buffer
T_STOP = 0.5     # s of travel that must fit in the free space


@torch.no_grad()
def read_z(model, head, obs):
    """Predicted (front clearance m, centre roughness m) over the next second, from z."""
    x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
    y = head(model.policy.features_extractor(x))[0].cpu().numpy()
    return float(y[FRONT]), float(y[CENTRE])


@torch.no_grad()
def read_raw(obs):
    """Measured (front clearance m, centre roughness m) at this step, from LiDAR and depth."""
    y = now({k: torch.as_tensor(v[None]) for k, v in obs.items()})[0].numpy()
    rough = float(y[CENTRE]) if np.isfinite(y[CENTRE]) else 0.0
    return float(y[FRONT]), rough


def shield(action, front, rough, rough_max):
    """Returns (action, intervened)."""
    a = np.array(action, np.float32)
    v = V_MAX * (a[0] + 1) / 2
    v_obstacle = max(0.0, (front - SAFE - MARGIN) / T_STOP)
    v_terrain = max(V_MIN, V_MAX * (1 - rough / rough_max))
    v_allowed = min(v_obstacle, v_terrain)
    if v <= v_allowed:
        return a, False
    a[0] = 2 * v_allowed / V_MAX - 1
    return a, True
