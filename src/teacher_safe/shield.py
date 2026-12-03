"""Safety shield: reads clearance and roughness from the policy's embedding z (via the aux head)
and caps the forward speed. Turning is untouched (and is largest when v is small).

    obstacle close : v <= (front - SAFE - MARGIN) / HORIZON
    rough terrain  : v <= V_MAX * (1 - rough / rough_max), never below V_MIN
    the smaller cap wins
"""
import numpy as np
import torch

V_MAX = 0.8      # m/s, must match env_core.v_max
V_MIN = 0.1      # m/s, slowest speed the roughness cap allows
SAFE = 0.3       # m, env collision distance (env_core.safe)
MARGIN = 0.15    # m, extra buffer
HORIZON = 0.5    # s of travel that must fit in the free space


@torch.no_grad()
def read_z(model, head, obs):
    """Predicted (front clearance m, roughness m) from z for one numpy observation."""
    x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
    front, rough = head(model.policy.features_extractor(x))[0].cpu().numpy()
    return float(front), float(rough)


def shield(action, front, rough, rough_max):
    """Returns (action, intervened)."""
    a = np.array(action, np.float32)
    v = V_MAX * (a[0] + 1) / 2
    v_obstacle = max(0.0, (front - SAFE - MARGIN) / HORIZON)
    v_terrain = max(V_MIN, V_MAX * (1 - rough / rough_max))
    v_allowed = min(v_obstacle, v_terrain)
    if v <= v_allowed:
        return a, False
    a[0] = 2 * v_allowed / V_MAX - 1
    return a, True
