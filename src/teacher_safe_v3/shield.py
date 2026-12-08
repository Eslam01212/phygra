"""v3 safety shield: v2's speed caps and turns, plus a tilt steer and a stall release. Stateful (one per episode).

    obstacle close : v <= (front - SAFE - MARGIN) / T_STOP
                     front is now the MIN range in the env's collision cone (physics.clearance), so it sees
                     corners / poles and the 30..45 deg beams that end the episode (v1/v2 did not)
    rough terrain  : v <= V_MAX * (1 - rough_centre / rough_max), never below V_MIN
    the smaller cap wins; blocked front -> turn toward the freer side; rough ahead -> nudge (as in v2)
  new in v3:
    tilt steer     : if the tilt (z: predicted worst over the next second; raw: IMU now) is above TILT_WARN,
                     turn toward the smoother side. Data: tilt episodes had the HIGHEST shield activity
                     (33-45% of steps) and still tipped over, so slowing down alone does not stop a tilt.
    stall release  : if the goal distance has not dropped by STALL_PROGRESS m in the last STALL_STEPS steps,
                     keep only the hard obstacle limit (front > SAFE) for RELAX_STEPS steps.
                     Data: the shield turned stuck-but-alive episodes into full 1000-step timeouts
                     (v1 map2 seed 2: 19 -> 38 timeouts).
    SHIELD_TILT=0 / SHIELD_STALL=0 switch each new part off (ablation).

Two sources for the 7 values (clearance L/F/R, roughness L/C/R, tilt):
    read_z    the risk head's prediction from z: worst value over the NEXT second (ppo_aux_shield)
    read_raw  the sensors at this step: LiDAR, depth, IMU tilt (ppo_aux_shield_raw)
"""
import os, math
from collections import deque
import numpy as np
import torch
from physics import now

V_MAX = 0.8          # m/s, must match env_core.v_max
V_MIN = 0.3          # m/s, slowest speed the roughness cap allows (keeps momentum to climb)
SAFE = 0.3           # m, env collision distance (env_core.safe)
MARGIN = 0.15        # m, extra buffer
T_STOP = 0.5         # s of travel that must fit in the free space
TURN_MIN = 0.4       # |action[1]| forced when the front is blocked
TURN_ROUGH = 0.2     # |action[1]| nudge toward the smoother side
SMOOTHER = 0.7       # a side is "clearly smoother" if its roughness < SMOOTHER x centre roughness
TILT_WARN = math.radians(float(os.getenv("TILT_WARN_DEG", "18")))   # env ends the episode at 30 deg
TURN_TILT = 0.3      # |action[1]| when the tilt warning is on
STALL_STEPS, STALL_PROGRESS, RELAX_STEPS = 50, 0.25, 30            # 5 s, 0.25 m, 3 s
USE_TILT = os.getenv("SHIELD_TILT", "1") == "1"
USE_STALL = os.getenv("SHIELD_STALL", "1") == "1"


@torch.no_grad()
def read_z(model, head, obs, tilt_now=None):
    """Predicted (7,) [clr L, F, R, rough L, C, R, tilt] over the next second, from z."""
    x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
    return head(model.policy.features_extractor(x))[0].cpu().numpy()


@torch.no_grad()
def read_raw(model, head, obs, tilt_now=0.0):
    """Measured (7,) [clr L, F, R, rough L, C, R, tilt] at this step, from LiDAR, depth and the IMU."""
    y = now({k: torch.as_tensor(v[None]) for k, v in obs.items()})[0].numpy()
    y = np.where(np.isfinite(y), y, 0.0)                      # no valid ground pixels -> no roughness cap
    return np.append(y, tilt_now)


class Shield:
    def __init__(self, rough_max):
        self.rough_max = rough_max
        self.reset()

    def reset(self):
        self.dist = deque(maxlen=STALL_STEPS + 1)
        self.relax = 0

    def __call__(self, action, y, dist):
        """y: 7 values from read_z / read_raw, dist: goal distance (m). Returns (action, intervened)."""
        cl, cf, cr, rl, rc, rr, tilt = (float(v) for v in y)
        a = np.array(action, np.float32)

        if self.relax > 0:
            self.relax -= 1
        elif USE_STALL:
            self.dist.append(dist)
            if len(self.dist) == self.dist.maxlen and self.dist[0] - dist < STALL_PROGRESS:
                self.relax, self.dist = RELAX_STEPS, deque(maxlen=STALL_STEPS + 1)
        relaxed = self.relax > 0

        v = V_MAX * (a[0] + 1) / 2
        if relaxed:                                            # hard limit only
            v_obstacle, v_terrain = max(0.0, (cf - SAFE) / T_STOP), V_MAX
        else:
            v_obstacle = max(0.0, (cf - SAFE - MARGIN) / T_STOP)
            v_terrain = max(V_MIN, V_MAX * (1 - rc / self.rough_max))
        v_allowed = min(v_obstacle, v_terrain)
        hit = False
        if v > v_allowed:
            hit = True
            a[0] = 2 * v_allowed / V_MAX - 1
            if v_obstacle < V_MIN and abs(a[1]) < TURN_MIN:        # blocked: rotate toward the freer side
                a[1] = TURN_MIN if cl >= cr else -TURN_MIN         # +: left (ROS)
            elif v_terrain <= v_obstacle and abs(a[1]) < TURN_ROUGH:   # rough ahead: drift to the smoother side
                if min(rl, rr) < SMOOTHER * rc:
                    a[1] = float(np.clip(a[1] + (TURN_ROUGH if rl < rr else -TURN_ROUGH), -1, 1))
        if USE_TILT and not relaxed and tilt > TILT_WARN and abs(a[1]) < TURN_TILT \
                and abs(rl - rr) > 0.1 * max(rl, rr, 1e-3):        # tipping: steer to the smoother side
            a[1] = TURN_TILT if rl < rr else -TURN_TILT
            hit = True
        return a, hit
