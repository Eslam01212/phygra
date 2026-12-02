#!/usr/bin/env python3
"""Fair test of every trained variant: same 200 test goals, same reset seeds, clean obs.

Writes results/episodes.csv (one row per episode) and results/summary.csv.
Navigation: success, collision, timeout, SPL. Physics check: each encoder is
evaluated on ONE common pool of transitions collected from all models' test
episodes, so physics metrics differ only by encoder.
"""
import os, glob, csv, math
os.environ.setdefault("ROS_DOMAIN_ID", "1")
os.environ.setdefault("GAZEBO_MASTER_URI", "http://127.0.0.1:1")
import numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from physics_aux import clearance, depth_sd, se2
from train_teacher_phy import goals, DEVICE, HERE

N_TEST, TEST_GOAL_SEED, TEST_RESET_SEED = 200, 2002, 40_000
PROBE_EPISODES, WIN = 20, 24  # per model: first window of 20 episodes goes to the common pool


def run_model(model, env, goal_set):
    rows, pool = [], []
    for i, g in enumerate(goal_set):
        obs, _ = env.reset(seed=TEST_RESET_SEED + i, options={"goal": g})
        c = env.core
        start = np.array([c.x, c.y])
        shortest = max(float(np.hypot(*(np.asarray(g) - start))) - 0.5, 1e-3)
        obs_l, pose_l, path, done = [obs], [(c.x, c.y, c.yaw)], 0.0, False
        trunc = False
        while not (done or trunc):
            obs, _, done, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            path += float(np.hypot(c.x - pose_l[-1][0], c.y - pose_l[-1][1]))
            obs_l.append(obs); pose_l.append((c.x, c.y, c.yaw))
        win = bool(info["is_success"])
        rows.append(dict(goal=i, success=int(win), collision=int(done and not win),
                         timeout=int(trunc and not done), steps=len(obs_l) - 1,
                         spl=float(win) * shortest / max(path, shortest)))
        if i < PROBE_EPISODES and len(obs_l) > WIN + 1:
            pool.append(({k: np.stack([o[k] for o in obs_l[:WIN + 1]]) for k in obs},
                         np.array(pose_l[:WIN + 1], np.float32)))
    return rows, pool


def ridge_r2(x, y, tr, te, lam=10.0):
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-5
    x = np.c_[(x - mu) / sd, np.ones(len(x))]
    reg = lam * np.eye(x.shape[1]); reg[-1, -1] = 0
    w = np.linalg.solve(x[tr].T @ x[tr] + reg, x[tr].T @ y[tr])
    e = y[te] - x[te] @ w
    return float(np.mean(1 - (e ** 2).sum(0) / ((y[te] - y[te].mean(0)) ** 2).sum(0)))


def spearman(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def physics_check(model, pool):
    """Probe R2 (held-out windows) and within-window RSA for each quantity."""
    enc = model.policy.features_extractor
    Z0, Z1, T = [], [], {"motion": [], "clear": [], "depth": []}
    rsa = {"motion": [], "clearance": [], "temporal": [], "depth_sd": []}
    iu = np.triu_indices(WIN, 1)
    for o, p in pool:
        o = {k: torch.as_tensor(v, device=DEVICE) for k, v in o.items()}
        p = torch.as_tensor(p, device=DEVICE)
        z = enc(o).cpu().numpy()
        z0, z1 = z[:-1], z[1:]
        mot = se2(p[:-1], p[1:]).cpu().numpy()
        clr = clearance(o["lidar"][:-1]).cpu().numpy()
        dsd = depth_sd(o["depth"][:-1]).cpu().numpy()
        Z0.append(z0); Z1.append(z1); T["motion"].append(mot); T["clear"].append(clr); T["depth"].append(dsd)
        lat = np.linalg.norm(z0[:, None] - z0[None], axis=-1)[iu]
        dyn = np.linalg.norm((z1 - z0)[:, None] - (z1 - z0)[None], axis=-1)[iu]
        tgt = {"motion": (dyn, np.linalg.norm((mot[:, None] - mot[None]) / [.2, .2, .25], axis=-1)[iu]),
               "clearance": (lat, np.linalg.norm(clr[:, None] - clr[None], axis=-1)[iu]),
               "temporal": (lat, np.abs(np.arange(WIN)[:, None] - np.arange(WIN)[None])[iu].astype(float)),
               "depth_sd": (lat, np.abs(dsd[:, None] - dsd[None])[iu])}
        for k, (a, b) in tgt.items():
            ok = np.isfinite(b)
            if ok.sum() > 20 and b[ok].std() > 1e-6:
                rsa[k].append(spearman(a[ok], b[ok]))
    n = len(pool)
    win_id = np.repeat(np.arange(n), WIN)
    tr, te = np.flatnonzero(win_id % 2 == 0), np.flatnonzero(win_id % 2 == 1)
    Z0, Z1 = np.concatenate(Z0), np.concatenate(Z1)
    mot, clr, dsd = (np.concatenate(T[k]) for k in ("motion", "clear", "depth"))
    g = np.isfinite(dsd)
    out = {"r2_motion_dyaw": ridge_r2(np.c_[Z0, Z1], mot[:, 2:3], tr, te),
           "r2_motion_dx": ridge_r2(np.c_[Z0, Z1], mot[:, :1], tr, te),
           "r2_clearance": ridge_r2(Z0, clr, tr, te),
           "r2_depth_sd": ridge_r2(Z0, dsd[:, None], tr[g[tr]], te[g[te]])}
    out.update({f"rsa_{k}": float(np.mean(v)) if v else float("nan") for k, v in rsa.items()})
    return out


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar p-value on paired 0/1 outcomes."""
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n, k = n01 + n10, min(n01, n10)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    runs = sorted(p[:-5] for p in glob.glob(os.path.join(HERE, "models", "best_*.done")))
    if not runs:
        raise SystemExit("No finished runs in models/")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    env = RosNavEnv(use_corruption=False)
    test = goals(env, N_TEST, TEST_GOAL_SEED, "test_goals_200.npy")
    episodes, pool, models = [], [], {}
    try:
        for r in runs:
            name = os.path.basename(r)[5:]  # <variant>_s<seed>
            model = PPO.load(r + ".zip", device=DEVICE)
            rows, p = run_model(model, env, test)
            variant, seed = name.rsplit("_s", 1)
            episodes += [dict(variant=variant, seed=int(seed), **x) for x in rows]
            pool += p
            models[name] = model
            print(f"[test] {name}: success {np.mean([x['success'] for x in rows]):.3f}", flush=True)
    finally:
        env.close()

    with open(os.path.join(HERE, "results", "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(episodes[0]))
        w.writeheader(); w.writerows(episodes)

    phys = {name: physics_check(m, pool) for name, m in models.items()}
    summary = []
    for v in dict.fromkeys(e["variant"] for e in episodes):
        e = [x for x in episodes if x["variant"] == v]
        s = np.array([x["success"] for x in e])
        lo, hi = wilson(s.sum(), len(s))
        ref = {}
        for other in ("none", "all"):
            o = sorted((x for x in episodes if x["variant"] == other), key=lambda x: (x["seed"], x["goal"]))
            me = sorted(e, key=lambda x: (x["seed"], x["goal"]))
            same = [(a["success"], b["success"]) for a, b in zip(me, o) if (a["seed"], a["goal"]) == (b["seed"], b["goal"])]
            ref[f"p_vs_{other}"] = mcnemar(*map(np.array, zip(*same))) if same and other != v else float("nan")
        seeds = sorted({x["seed"] for x in e})
        row = dict(variant=v, seeds=len(seeds), episodes=len(s), success=s.mean(), ci_low=lo, ci_high=hi,
                   success_sd_over_seeds=float(np.std([np.mean([x["success"] for x in e if x["seed"] == k]) for k in seeds])),
                   collision=np.mean([x["collision"] for x in e]), timeout=np.mean([x["timeout"] for x in e]),
                   spl=np.mean([x["spl"] for x in e]), **ref)
        for key in next(iter(phys.values())):
            row[key] = float(np.mean([phys[f"{v}_s{k}"][key] for k in seeds]))
        summary.append(row)

    with open(os.path.join(HERE, "results", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()} for r in summary)
    for r in summary:
        print(f"{r['variant']:>13}: success {r['success']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
              f"  SPL {r['spl']:.3f}  p_vs_none {r['p_vs_none']:.3g}  p_vs_all {r['p_vs_all']:.3g}"
              f"  RSA motion {r['rsa_motion']:.2f} clear {r['rsa_clearance']:.2f}"
              f" temporal {r['rsa_temporal']:.2f} depth {r['rsa_depth_sd']:.2f}")
    print("[saved] results/episodes.csv, results/summary.csv")


if __name__ == "__main__":
    main()
