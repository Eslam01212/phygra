#!/usr/bin/env python3
"""v2 success test (shields use the v2 steering-aware shield and quantile risk head): same 100 goals, same reset seeds, clean observations, for every trained seed.

    ppo                 plain PPO model
    ppo_aux             PPO + aux losses model, policy alone
    ppo_aux_shield      same ppo_aux model + shield, risk predicted from z (next second)
    ppo_aux_shield_raw  same ppo_aux model + shield, risk measured by the sensors (this step)

Outputs results/episodes_<MAP>.csv (one row per episode) and results/summary_<MAP>.csv (one row per run).
Env vars: MAP (name of the world, default map1; new map = new goals), N_TEST (default 100),
          SHIELD (default 1; 0 = skip both shield runs).
"""
import os, glob, csv, math
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from shield import read_z, read_raw, shield
from aux import RiskHead
from train import goals, DEVICE, HERE

N_TEST = int(os.getenv("N_TEST", "100"))
MAP = os.getenv("MAP", "map1")
SHIELD = os.getenv("SHIELD", "1") == "1"
RUNS = ("ppo", "ppo_aux", "ppo_aux_shield", "ppo_aux_shield_raw")
TEST_GOAL_SEED, TEST_RESET_SEED = 2002, 40_000
TILT = math.radians(30.0)  # env tilt limit (env_utils.compute_reward)


def episode(model, env, goal, seed, mode="plain", head=None, rough_max=None):
    """mode: plain | z (shield from the aux head) | raw (shield from the sensors)."""
    obs, _ = env.reset(seed=seed, options={"goal": goal})
    done = trunc = False
    steps = n_int = 0
    while not (done or trunc):
        action = model.predict(obs, deterministic=True)[0]
        if mode != "plain":
            risk = read_z(model, head, obs) if mode == "z" else read_raw(obs)
            action, hit = shield(action, risk, rough_max)
            n_int += hit
        obs, _, done, trunc, info = env.step(action)
        steps += 1
    win = bool(info["is_success"])
    hit = done and not win and info["min_scan"] < env.core.safe
    tilt = done and not win and not hit and max(abs(info["roll"]), abs(info["pitch"])) > TILT
    return dict(success=int(win), collision=int(hit), tilt=int(tilt), timeout=int(trunc and not done),
                steps=steps, interventions=round(n_int / max(steps, 1), 4))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(rows, a, b, key="success"):
    """Exact two-sided McNemar p-value: run a vs run b on the same (seed, goal) pairs."""
    ref = {(r["seed"], r["goal"]): r[key] for r in rows if r["run"] == b}
    pairs = [(r[key], ref[(r["seed"], r["goal"])]) for r in rows if r["run"] == a and (r["seed"], r["goal"]) in ref]
    n01 = sum(1 for x, y in pairs if x == 0 and y == 1)
    n10 = sum(1 for x, y in pairs if x == 1 and y == 0)
    n, k = n01 + n10, min(n01, n10)
    if not pairs:
        return float("nan")
    return 1.0 if n == 0 else round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def write_csv(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    env = RosNavEnv(use_corruption=False)
    test_goals = goals(env, N_TEST, TEST_GOAL_SEED, f"test_goals_{N_TEST}_{MAP}.npy")
    jobs = []  # (run label, model file, seed, mode)
    for done_file in sorted(glob.glob(os.path.join(HERE, "models", "best_*_s*.done"))):
        base = done_file[:-5]
        run, seed = os.path.basename(base)[5:].rsplit("_s", 1)
        jobs.append((run, base, int(seed), "plain"))
        if run == "ppo_aux" and SHIELD:
            jobs.append(("ppo_aux_shield", base, int(seed), "z"))
            jobs.append(("ppo_aux_shield_raw", base, int(seed), "raw"))
    rows = []
    try:
        for run, base, seed, mode in jobs:
            model = PPO.load(base + ".zip", device=DEVICE)
            head = rough_max = None
            if mode != "plain":
                ck = torch.load(base + "_head.pt", map_location=DEVICE)
                head = RiskHead().to(DEVICE)
                head.load_state_dict(ck["head"])
                rough_max = ck["rough_max"] if mode == "z" else ck["rough_max_raw"]
            for i, g in enumerate(test_goals):
                r = episode(model, env, g, TEST_RESET_SEED + i, mode, head, rough_max)
                rows.append(dict(run=run, seed=seed, goal=i, **r))
            last = [r for r in rows if r["run"] == run and r["seed"] == seed]
            print(f"[test] {run} s{seed}: success {np.mean([r['success'] for r in last]):.2f}", flush=True)
    finally:
        env.close()
    write_csv(f"episodes_{MAP}.csv", rows)

    summary = []
    for run in RUNS:
        rs = [r for r in rows if r["run"] == run]
        if not rs:
            continue
        per_seed = [np.mean([r["success"] for r in rs if r["seed"] == s]) for s in sorted({r["seed"] for r in rs})]
        k, n = sum(r["success"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        summary.append(dict(
            run=run, seeds=len(per_seed), episodes=n,
            success=round(k / n, 3), success_ci95=f"[{lo:.3f}, {hi:.3f}]",
            success_seed_sd=round(float(np.std(per_seed)), 3),
            collision=round(float(np.mean([r["collision"] for r in rs])), 3),
            tilt=round(float(np.mean([r["tilt"] for r in rs])), 3),
            timeout=round(float(np.mean([r["timeout"] for r in rs])), 3),
            steps_success=round(float(np.mean([r["steps"] for r in rs if r["success"]] or [np.nan])), 1),
            interventions=round(float(np.mean([r["interventions"] for r in rs])), 3),
            p_success_vs_ppo=mcnemar_p(rows, run, "ppo"),
            p_success_vs_ppo_aux=mcnemar_p(rows, run, "ppo_aux")))
    write_csv(f"summary_{MAP}.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
