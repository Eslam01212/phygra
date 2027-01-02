#!/usr/bin/env python3
"""v3 success test: same 100 goals, same reset seeds, clean observations, for every trained seed.

    ppo                 plain PPO model (copied from ../teacher_safe/models, not retrained)
    ppo_aux             PPO + v3 aux losses, policy alone
    ppo_aux_shield      same ppo_aux model + v3 shield, risk predicted from z (next second)
    ppo_aux_shield_raw  same ppo_aux model + v3 shield, risk measured by the sensors (this step)

Outputs results/episodes_<MAP>.csv (one row per episode, now with diagnostics: where the robot ended, how far
from the goal, mean speed, max tilt, closest obstacle, steps spent standing still) and results/summary_<MAP>.csv
(one row per run: mean +- SD over seeds, pooled rates, paired McNemar p-values for success and for crashes).
Env vars: MAP (name of the world, default map1), N_TEST (default 100), SHIELD (default 1; 0 = skip shields),
          SHIELD_TILT / SHIELD_STALL (default 1; 0 = switch that shield part off), RUNS (comma list filter).
"""
import os, glob, csv, math
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from shield import read_z, read_raw, Shield
from aux import RiskHead
from train import goals, DEVICE, HERE

N_TEST = int(os.getenv("N_TEST", "100"))
MAP = os.getenv("MAP", "map1")
SHIELD = os.getenv("SHIELD", "1") == "1"
ALL_RUNS = ("ppo", "ppo_aux", "ppo_aux_shield", "ppo_aux_shield_raw")
RUNS = tuple(os.getenv("RUNS", ",".join(ALL_RUNS)).split(","))
TEST_GOAL_SEED, TEST_RESET_SEED = 2002, 40_000
TILT = math.radians(30.0)  # env tilt limit (env_utils.compute_reward)


def episode(model, env, goal, seed, mode="plain", head=None, shield=None):
    """mode: plain | z (shield from the risk head) | raw (shield from the sensors)."""
    obs, _ = env.reset(seed=seed, options={"goal": goal})
    c = env.core
    x0, y0 = c.x, c.y
    dist = d0 = math.hypot(c.goal_x - c.x, c.goal_y - c.y)
    if shield is not None:
        shield.reset()
    done = trunc = False
    steps = n_int = still = 0
    speed, max_tilt, min_clear = [], 0.0, 99.0
    while not (done or trunc):
        action = model.predict(obs, deterministic=True)[0]
        if mode != "plain":
            tilt_now = max(abs(c.roll), abs(c.pitch))
            y = (read_z if mode == "z" else read_raw)(model, head, obs, tilt_now)
            action, hit = shield(action, y, dist)
            n_int += hit
        obs, _, done, trunc, info = env.step(action)
        steps += 1
        dist = info["dist"]
        v = abs(c.v_meas)
        speed.append(v)
        still += v < 0.05
        max_tilt = max(max_tilt, abs(info["roll"]), abs(info["pitch"]))
        min_clear = min(min_clear, info["min_scan"])
    win = bool(info["is_success"])
    hit = done and not win and info["min_scan"] < c.safe
    tilt = done and not win and not hit and max(abs(info["roll"]), abs(info["pitch"])) > TILT
    return dict(success=int(win), collision=int(hit), tilt=int(tilt), timeout=int(trunc and not done),
                steps=steps, interventions=round(n_int / max(steps, 1), 4),
                start_dist=round(d0, 2), final_dist=round(dist, 2), mean_speed=round(float(np.mean(speed)), 3),
                still_frac=round(still / max(steps, 1), 3), max_tilt_deg=round(math.degrees(max_tilt), 1),
                min_clear=round(min_clear, 3), x0=round(x0, 2), y0=round(y0, 2),
                x_end=round(c.x, 2), y_end=round(c.y, 2))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(rows, a, b, key="success"):
    """Exact two-sided McNemar p-value: run a vs run b on the same (seed, goal) pairs."""
    ref = {(r["seed"], r["goal"]): r[key] for r in rows if r["run"] == b}
    pairs = [(r[key], ref[(r["seed"], r["goal"])]) for r in rows if r["run"] == a and (r["seed"], r["goal"]) in ref]
    if not pairs:
        return float("nan")
    n01 = sum(1 for x, y in pairs if x == 0 and y == 1)
    n10 = sum(1 for x, y in pairs if x == 1 and y == 0)
    n, k = n01 + n10, min(n01, n10)
    return 1.0 if n == 0 else round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def write_csv(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_sd(rs, key):
    per_seed = [np.mean([r[key] for r in rs if r["seed"] == s]) for s in sorted({r["seed"] for r in rs})]
    sd = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
    return f"{100 * np.mean(per_seed):.1f} +- {100 * sd:.1f}"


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
    jobs = [j for j in jobs if j[0] in RUNS]
    rows = []
    try:
        for run, base, seed, mode in jobs:
            model = PPO.load(base + ".zip", device=DEVICE)
            head = shield = None
            if mode != "plain":
                ck = torch.load(base + "_head.pt", map_location=DEVICE, weights_only=False)
                head = RiskHead().to(DEVICE)
                head.load_state_dict(ck["head"])
                shield = Shield(ck["rough_max"] if mode == "z" else ck["rough_max_raw"])
            for i, g in enumerate(test_goals):
                r = episode(model, env, g, TEST_RESET_SEED + i, mode, head, shield)
                rows.append(dict(run=run, seed=seed, goal=i, **r))
            last = [r for r in rows if r["run"] == run and r["seed"] == seed]
            print(f"[test] {run} s{seed}: success {np.mean([r['success'] for r in last]):.2f}  "
                  f"collision {np.mean([r['collision'] for r in last]):.2f}  "
                  f"tilt {np.mean([r['tilt'] for r in last]):.2f}  "
                  f"timeout {np.mean([r['timeout'] for r in last]):.2f}", flush=True)
    finally:
        env.close()
    for r in rows:
        r["crash"] = r["collision"] + r["tilt"]
    write_csv(f"episodes_{MAP}.csv", rows)

    summary = []
    for run in ALL_RUNS:
        rs = [r for r in rows if r["run"] == run]
        if not rs:
            continue
        k, n = sum(r["success"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        summary.append(dict(
            run=run, seeds=len({r["seed"] for r in rs}), episodes=n,
            success=round(k / n, 3), success_ci95=f"[{lo:.3f}, {hi:.3f}]",
            success_seeds=mean_sd(rs, "success"), collision_seeds=mean_sd(rs, "collision"),
            tilt_seeds=mean_sd(rs, "tilt"), timeout_seeds=mean_sd(rs, "timeout"), crash_seeds=mean_sd(rs, "crash"),
            steps_success=round(float(np.mean([r["steps"] for r in rs if r["success"]] or [np.nan])), 1),
            interventions=round(float(np.mean([r["interventions"] for r in rs])), 3),
            p_success_vs_ppo=mcnemar_p(rows, run, "ppo"),
            p_success_vs_ppo_aux=mcnemar_p(rows, run, "ppo_aux"),
            p_crash_vs_ppo=mcnemar_p(rows, run, "ppo", "crash")))
    write_csv(f"summary_{MAP}.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
