#!/usr/bin/env python3
"""Fair test of every trained model: same goals, same reset seeds, clean observations.

For each model:
  1. Fit the shield probe (z -> front clearance) on the 40 VALIDATION goals.
  2. Run the TEST goals once per arm:
       plain         policy alone
       shield_z      shield using free space predicted from the policy's embedding z
       shield_lidar  shield using the true LiDAR free space (upper bound, needs no z)
  3. Physics validation of z on ONE common pool of transitions from all models.

Outputs: results/episodes.csv, results/summary.csv, results/physics.csv
Env vars: N_TEST (default 100), ARMS (default plain,shield_z,shield_lidar)
"""
import os, glob, csv, math
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from physics_aux import clearance, depth_sd, se2, MOTION_UNIT
from shield import embed, front_clearance, fit_probe, predict, shield
from train_teacher_phy import goals, DEVICE, HERE, N_VAL, VAL_GOAL_SEED, VAL_RESET_SEED

N_TEST = int(os.getenv("N_TEST", "100"))
ARMS = os.getenv("ARMS", "plain,shield_z,shield_lidar").split(",")
TEST_GOAL_SEED, TEST_RESET_SEED = 2002, 40_000
PROBE_EPISODES, WIN = 20, 24  # per model, first window of 20 plain test episodes -> common pool


# ---------------- running episodes ----------------
def episode(model, env, goal, seed, arm="plain", probe=None):
    """One episode. Returns (row, obs_list, pose_list, z_list, front_true, front_pred)."""
    obs, _ = env.reset(seed=seed, options={"goal": goal})
    c = env.core
    start, prev = np.array([c.x, c.y]), (c.x, c.y)
    shortest = max(float(np.hypot(*(np.asarray(goal) - start))) - 0.5, 1e-3)
    obs_l, pose_l, z_l, f_true, f_pred = [obs], [(c.x, c.y, c.yaw)], [], [], []
    path, n_int, done, trunc, info = 0.0, 0, False, False, {}
    while not (done or trunc):
        action = model.predict(obs, deterministic=True)[0]
        z, ft = embed(model, obs), front_clearance(obs)
        z_l.append(z); f_true.append(ft)
        if probe is not None:
            f_pred.append(predict(probe, z))
        if arm == "shield_z":
            action, hit = shield(action, f_pred[-1])
            n_int += hit
        elif arm == "shield_lidar":
            action, hit = shield(action, ft)
            n_int += hit
        obs, _, done, trunc, info = env.step(action)
        path += float(np.hypot(c.x - prev[0], c.y - prev[1])); prev = (c.x, c.y)
        obs_l.append(obs); pose_l.append((c.x, c.y, c.yaw))
    win = bool(info.get("is_success", False))
    steps = len(obs_l) - 1
    row = dict(success=int(win), collision=int(done and not win), timeout=int(trunc and not done),
               steps=steps, spl=float(win) * shortest / max(path, shortest),
               interventions=n_int / max(steps, 1))
    return row, obs_l, pose_l, z_l, f_true, f_pred


def fit_shield_probe(model, env):
    """Probe z -> front clearance, fitted on the validation goals only."""
    Z, y = [], []
    for i, g in enumerate(goals(env, N_VAL, VAL_GOAL_SEED, "val_goals_40.npy")):
        _, _, _, z, ft, _ = episode(model, env, g, VAL_RESET_SEED + i)
        Z += z; y += ft
    return fit_probe(np.array(Z), np.array(y))


# ---------------- physics validation of z ----------------
def ridge_r2(x, y, tr, te, lam=10.0):
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-5
    x = np.c_[(x - mu) / sd, np.ones(len(x))]
    reg = lam * np.eye(x.shape[1]); reg[-1, -1] = 0
    w = np.linalg.solve(x[tr].T @ x[tr] + reg, x[tr].T @ y[tr])
    e = y[te] - x[te] @ w
    return float(np.mean(1 - (e ** 2).sum(0) / ((y[te] - y[te].mean(0)) ** 2).sum(0)))


def spearman(a, b):
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


@torch.no_grad()
def physics_check(model, pool):
    """Does z encode each quantity? Probe R2 (held-out windows) + within-window RSA (Spearman)."""
    enc, iu = model.policy.features_extractor, np.triu_indices(WIN, 1)
    Z0, Z1, MOT, CLR, DSD = [], [], [], [], []
    rsa = {"motion": [], "clearance": [], "temporal": [], "depth": []}
    for o, p in pool:
        o = {k: torch.as_tensor(v, device=DEVICE) for k, v in o.items()}
        p = torch.as_tensor(p, device=DEVICE)
        z = enc(o).cpu().numpy(); z0, z1 = z[:-1], z[1:]
        mot = (se2(p[:-1], p[1:]) / p.new_tensor(MOTION_UNIT)).cpu().numpy()
        clr = clearance(o["lidar"][:-1]).cpu().numpy()
        dsd = depth_sd(o["depth"][:-1]).cpu().numpy()
        Z0.append(z0); Z1.append(z1); MOT.append(mot); CLR.append(clr); DSD.append(dsd)
        lat = np.linalg.norm(z0[:, None] - z0[None], axis=-1)[iu]
        dyn = np.linalg.norm((z1 - z0)[:, None] - (z1 - z0)[None], axis=-1)[iu]
        pairs = {"motion": (dyn, np.linalg.norm(mot[:, None] - mot[None], axis=-1)[iu]),
                 "clearance": (lat, np.linalg.norm(clr[:, None] - clr[None], axis=-1)[iu]),
                 "temporal": (lat, np.abs(np.arange(WIN)[:, None] - np.arange(WIN)[None])[iu].astype(float)),
                 "depth": (lat, np.abs(dsd[:, None] - dsd[None])[iu])}
        for k, (a, b) in pairs.items():
            ok = np.isfinite(b)
            if ok.sum() > 20 and b[ok].std() > 1e-6:
                rsa[k].append(spearman(a[ok], b[ok]))
    win_id = np.repeat(np.arange(len(pool)), WIN)
    tr, te = np.flatnonzero(win_id % 2 == 0), np.flatnonzero(win_id % 2 == 1)
    Z0, Z1, MOT, CLR, DSD = map(np.concatenate, (Z0, Z1, MOT, CLR, DSD))
    g = np.isfinite(DSD)
    out = {"r2_motion": ridge_r2(np.c_[Z0, Z1], MOT[:, [0, 2]], tr, te),  # dx, dyaw (dy ~ 0 for this robot)
           "r2_clearance": ridge_r2(Z0, CLR, tr, te),
           "r2_depth": ridge_r2(Z0, DSD[:, None], tr[g[tr]], te[g[te]])}
    out.update({f"rsa_{k}": float(np.mean(v)) if v else float("nan") for k, v in rsa.items()})
    return out


# ---------------- statistics ----------------
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar p-value on paired 0/1 outcomes."""
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n, k = n01 + n10, min(n01, n10)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_p(rows, ref, key):
    """McNemar on `key`, paired by (seed, goal)."""
    r = {(x["seed"], x["goal"]): x[key] for x in ref}
    pairs = [(x[key], r[(x["seed"], x["goal"])]) for x in rows if (x["seed"], x["goal"]) in r]
    return mcnemar(*map(np.array, zip(*pairs))) if pairs else float("nan")


def write_csv(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


# ---------------- main ----------------
def main():
    runs = sorted(p[:-5] for p in glob.glob(os.path.join(HERE, "models", "best_*.done")))
    if not runs:
        raise SystemExit("No finished runs in models/")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    env = RosNavEnv(use_corruption=False)
    test = goals(env, N_TEST, TEST_GOAL_SEED, f"test_goals_{N_TEST}.npy")
    episodes, pool, models, probe_mae = [], [], {}, {}
    try:
        for r in runs:
            name = os.path.basename(r)[5:]                      # <variant>_s<seed>
            variant, seed = name.rsplit("_s", 1)
            model = PPO.load(r + ".zip", device=DEVICE)
            probe = fit_shield_probe(model, env)
            err = []
            for arm in ARMS:
                for i, g in enumerate(test):
                    row, o, p, _, ft, fp = episode(model, env, g, TEST_RESET_SEED + i, arm, probe)
                    episodes.append(dict(variant=variant, seed=int(seed), arm=arm, goal=i, **row))
                    err += list(np.abs(np.array(fp) - np.array(ft)))
                    if arm == ARMS[0] and i < PROBE_EPISODES and len(o) > WIN + 1:
                        pool.append(({k: np.stack([x[k] for x in o[:WIN + 1]]) for k in o[0]},
                                     np.array(p[:WIN + 1], np.float32)))
                print(f"[test] {name} {arm}: success "
                      f"{np.mean([e['success'] for e in episodes[-len(test):]]):.3f}", flush=True)
            models[name], probe_mae[name] = model, float(np.mean(err))
    finally:
        env.close()
    write_csv("episodes.csv", episodes)

    # physics validation: every encoder on the same pool
    physics = []
    for name, m in models.items():
        variant, seed = name.rsplit("_s", 1)
        physics.append(dict(variant=variant, seed=int(seed), front_clearance_mae_m=probe_mae[name],
                            **physics_check(m, pool)))
    write_csv("physics.csv", physics)

    # navigation + safety summary per (variant, arm)
    ref = [e for e in episodes if e["variant"] == "none" and e["arm"] == "plain"]
    summary = []
    for v in dict.fromkeys(e["variant"] for e in episodes):
        for arm in ARMS:
            e = [x for x in episodes if x["variant"] == v and x["arm"] == arm]
            plain = [x for x in episodes if x["variant"] == v and x["arm"] == "plain"]
            s = np.array([x["success"] for x in e])
            lo, hi = wilson(s.sum(), len(s))
            ph = [p for p in physics if p["variant"] == v]
            summary.append(dict(
                variant=v, arm=arm, episodes=len(e), success=s.mean(), ci_low=lo, ci_high=hi,
                collision=np.mean([x["collision"] for x in e]), timeout=np.mean([x["timeout"] for x in e]),
                spl=np.mean([x["spl"] for x in e]), interventions=np.mean([x["interventions"] for x in e]),
                p_collision_vs_own_plain=paired_p(e, plain, "collision") if arm != "plain" else float("nan"),
                p_success_vs_none_plain=paired_p(e, ref, "success") if (v, arm) != ("none", "plain") else float("nan"),
                front_clearance_mae_m=np.mean([p["front_clearance_mae_m"] for p in ph]),
                rsa_clearance=np.mean([p["rsa_clearance"] for p in ph])))
    write_csv("summary.csv", summary)
    for r in summary:
        print(f"{r['variant']:>13} {r['arm']:>12}: success {r['success']:.3f} [{r['ci_low']:.2f},{r['ci_high']:.2f}]"
              f"  collision {r['collision']:.3f} (p vs plain {r['p_collision_vs_own_plain']:.3g})"
              f"  probe MAE {r['front_clearance_mae_m']:.2f} m")
    print("[saved] results/episodes.csv, results/summary.csv, results/physics.csv")


if __name__ == "__main__":
    main()
