"""v2 safety shield: caps the forward speed AND, when it has to stop the robot, turns it to the safer side.

    obstacle close : v <= (front - SAFE - MARGIN) / T_STOP
    rough terrain  : v <= V_MAX * (1 - rough_centre / rough_max), never below V_MIN
    the smaller cap wins (as in v1)
  new in v2:
    blocked front  : if the obstacle cap is below V_MIN and the policy barely turns, turn at least TURN_MIN
                     toward the side with more clearance (v1 just stopped the robot -> stalls, timeouts)
    rough ahead    : if the terrain cap binds and one side is clearly smoother, add a small turn toward it
                     (steer around rocks instead of only crawling over them -> fewer tilts)

Two sources for the 6 values (clearance L/F/R, roughness L/C/R):
    read_z    the risk head's prediction from z: worst value over the NEXT second (ppo_aux_shield)
    read_raw  the sensors at this step (ppo_aux_shield_raw, the "why not use the sensors?" baseline)
"""
import numpy as np
import torch
from physics import now

V_MAX = 0.8          # m/s, must match env_core.v_max
V_MIN = 0.3          # m/s, slowest speed the roughness cap allows (keeps momentum to climb)
SAFE = 0.3           # m, env collision distance (env_core.safe)
MARGIN = 0.15        # m, extra buffer
T_STOP = 0.5         # s of travel that must fit in the free space
TURN_MIN = 0.4       # |action[1]| forced when the front is blocked (x wheel-limited w, ~3.7 rad/s at v=0)
TURN_ROUGH = 0.2     # |action[1]| nudge toward the smoother side
SMOOTHER = 0.7       # a side is "clearly smoother" if its roughness < SMOOTHER x centre roughness


@torch.no_grad()
def read_z(model, head, obs):
    """Predicted (6,) [clr L, F, R, rough L, C, R] over the next second, from z."""
    x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
    return head(model.policy.features_extractor(x))[0].cpu().numpy()


@torch.no_grad()
def read_raw(obs):
    """Measured (6,) [clr L, F, R, rough L, C, R] at this step, from LiDAR and depth."""
    y = now({k: torch.as_tensor(v[None]) for k, v in obs.items()})[0].numpy()
    return np.where(np.isfinite(y), y, 0.0)                   # no valid ground pixels -> no roughness cap


def shield(action, y, rough_max):
    """y: 6 values from read_z / read_raw. Returns (action, intervened)."""
    cl, cf, cr, rl, rc, rr = (float(v) for v in y)
    a = np.array(action, np.float32)
    v = V_MAX * (a[0] + 1) / 2
    v_obstacle = max(0.0, (cf - SAFE - MARGIN) / T_STOP)
    v_terrain = max(V_MIN, V_MAX * (1 - rc / rough_max))
    v_allowed = min(v_obstacle, v_terrain)
    if v <= v_allowed:
        return a, False
    a[0] = 2 * v_allowed / V_MAX - 1
    if v_obstacle < V_MIN and abs(a[1]) < TURN_MIN:            # blocked: rotate toward the freer side
        a[1] = TURN_MIN if cl >= cr else -TURN_MIN             # +: left (ROS), LiDAR sector 30..90 deg
    elif v_terrain <= v_obstacle and abs(a[1]) < TURN_ROUGH:   # rough ahead: drift to the smoother side
        side = min(rl, rr)
        if side < SMOOTHER * rc:
            a[1] = float(np.clip(a[1] + (TURN_ROUGH if rl < rr else -TURN_ROUGH), -1, 1))
    return a, True
