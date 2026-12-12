#!/usr/bin/env python3
"""Logging pass (Gazebo up, NO training): replays test.py's 100 test goals with the same reset seeds
for every frozen ppo / ppo_aux model and records, at every step, what the analyses need.

    python3 analysis/collect.py                 # map1 (Gazebo running map1)
    MAP=map2 python3 analysis/collect.py        # another world (Gazebo running that world)
    OBS_EVERY=5 (default)                       # keep the raw observation every 5th step (for the shared pool)

One file per model: analysis/logs/<MAP>/<run>_s<seed>.npz (skipped if it exists), with per-step arrays
    ep, t                 episode index (= test goal index), step in episode
    z                     (64) encoder output the policy acted on
    phys_now, phys_fut    (6) clearance L/F/R + roughness L/C/R now, and worst over the next 1 s (physics.py)
    tilt_now, tilt_fut    max(|roll|, |pitch|) in degrees now, and max over the next 1 s
    v_cmd, w_act          commanded forward speed (m/s), turn action in [-1, 1]
    v_meas                measured forward speed (m/s)
    min_scan, dist        front LiDAR minimum (m), distance to goal (m)
    steps_to_end          steps left until the episode ends (0 = last observation before the end)
    fail_type             episode outcome on every row: 0 success, 1 collision, 2 tilt, 3 timeout, 4 other
    obs_idx               rows whose raw observation is kept in obs_depth / obs_lidar / obs_prop (float16)
and per-episode arrays ep_outcome (100,), ep_steps (100,).
The outcome of every episode is checked against results/episodes_<MAP>.csv when that file exists.
"""
import os, sys, glob, csv, math
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from physics import now, future, HORIZON
from train import goals, DEVICE

MAP = os.getenv("MAP", "map1")
N_TEST = int(os.getenv("N_TEST", "100"))
OBS_EVERY = int(os.getenv("OBS_EVERY", "5"))
TEST_GOAL_SEED, TEST_RESET_SEED = 2002, 40_000          # must match test.py
TILT = math.radians(30.0)
RUNS = ("ppo", "ppo_aux")


def worst_ahead(x, ep, horizon=HORIZON):
    """max of x over rows t..t+horizon within the same episode."""
    out = x.copy()
    for t in range(len(x)):
        j = t + 1
        while j < len(x) and j <= t + horizon and ep[j] == ep[t]:
            j += 1
        out[t] = x[t:j].max()
    return out


@torch.no_grad()
def run_model(model, env, test_goals):
    enc = model.policy.features_extractor
    rec = {k: [] for k in ("ep", "t", "z", "phys_now", "tilt_now", "v_cmd", "w_act", "v_meas",
                           "min_scan", "dist", "steps_to_end", "fail_type")}
    obs_keep = {"depth": [], "lidar": [], "prop": []}
    obs_idx, ep_outcome, ep_steps = [], [], []
    c = env.core
    for i, g in enumerate(test_goals):
        obs, _ = env.reset(seed=TEST_RESET_SEED + i, options={"goal": g})
        done = trunc = False
        t, rows0 = 0, len(rec["ep"])
        info = {"min_scan": float("nan"), "dist": float("nan")}
        while not (done or trunc):
            x = {k: torch.as_tensor(v[None], device=model.device) for k, v in obs.items()}
            z = enc(x)[0].cpu().numpy()
            action = model.predict(obs, deterministic=True)[0]
            row = len(rec["ep"])
            rec["ep"].append(i); rec["t"].append(t); rec["z"].append(z)
            rec["phys_now"].append(now({k: torch.as_tensor(v[None]) for k, v in obs.items()})[0].numpy())
            rec["tilt_now"].append(math.degrees(max(abs(c.roll), abs(c.pitch))))
            rec["v_cmd"].append(c.v_max * (float(action[0]) + 1) / 2)
            rec["w_act"].append(float(action[1]))
            rec["v_meas"].append(float(c.v_meas))
            rec["min_scan"].append(info["min_scan"]); rec["dist"].append(info["dist"])
            if t % OBS_EVERY == 0:
                obs_idx.append(row)
                for k in obs_keep:
                    obs_keep[k].append(obs[k].astype(np.float16))
            obs, _, done, trunc, info = env.step(action)
            t += 1
        win = bool(info["is_success"])
        hit = done and not win and info["min_scan"] < c.safe
        tilt = done and not win and not hit and max(abs(info["roll"]), abs(info["pitch"])) > TILT
        out = 0 if win else 1 if hit else 2 if tilt else 3 if (trunc and not done) else 4
        n = len(rec["ep"]) - rows0
        rec["steps_to_end"] += list(range(n - 1, -1, -1))
        rec["fail_type"] += [out] * n
        ep_outcome.append(out); ep_steps.append(t)
        print(f"  goal {i:3d}: {['success', 'collision', 'tilt', 'timeout', 'other'][out]:9s} {t} steps", flush=True)
    d = {k: np.asarray(v, np.float32) for k, v in rec.items()}
    for k in ("ep", "t", "steps_to_end", "fail_type"):
        d[k] = d[k].astype(np.int32)
    ep = d["ep"]
    d["phys_fut"] = future(d["phys_now"], np.r_[1, (ep[1:] != ep[:-1]).astype(int)]).astype(np.float32)
    d["tilt_fut"] = worst_ahead(d["tilt_now"], ep)
    d["obs_idx"] = np.asarray(obs_idx, np.int32)
    d["obs_depth"] = np.stack(obs_keep["depth"])
    d["obs_lidar"] = np.stack(obs_keep["lidar"])
    d["obs_prop"] = np.stack(obs_keep["prop"])
    d["ep_outcome"] = np.asarray(ep_outcome, np.int32)
    d["ep_steps"] = np.asarray(ep_steps, np.int32)
    return d


def check(run, seed, d):
    path = os.path.join(ROOT, "results", f"episodes_{MAP}.csv")
    if not os.path.exists(path):
        return
    ref = {int(r["goal"]): r for r in csv.DictReader(open(path)) if r["run"] == run and int(r["seed"]) == seed}
    if not ref:
        return
    same = sum(int(ref[i]["success"]) == int(o == 0) for i, o in enumerate(d["ep_outcome"]) if i in ref)
    print(f"[check] {run} s{seed}: success matches results/episodes_{MAP}.csv on {same}/{len(ref)} episodes")


def main():
    out = os.path.join(HERE, "logs", MAP)
    os.makedirs(out, exist_ok=True)
    env = RosNavEnv(use_corruption=False)
    test_goals = goals(env, N_TEST, TEST_GOAL_SEED, f"test_goals_{N_TEST}_{MAP}.npy")
    try:
        for done_file in sorted(glob.glob(os.path.join(ROOT, "models", "best_*_s*.done"))):
            base = done_file[:-5]
            run, seed = os.path.basename(base)[5:].rsplit("_s", 1)
            path = os.path.join(out, f"{run}_s{seed}.npz")
            if run not in RUNS or os.path.exists(path):
                continue
            print(f"[collect] {run} s{seed} on {MAP}", flush=True)
            d = run_model(PPO.load(base + ".zip", device=DEVICE), env, test_goals)
            np.savez_compressed(path, **d)
            check(run, int(seed), d)
            print(f"[saved] {path}: {len(d['ep'])} steps, {len(d['obs_idx'])} observations", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
