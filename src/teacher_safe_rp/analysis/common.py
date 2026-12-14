"""Shared helpers for the ppo vs ppo_aux analyses (no Gazebo, no training).

Logs written by collect.py:   analysis/logs/<MAP>/<run>_s<seed>.npz
Figures / tables:             analysis/out/<MAP>/
"""
import os, sys, glob, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # src/teacher_safe_rp
sys.path.insert(0, ROOT)
MAP = os.getenv("MAP", "map1")
LOGS = os.path.join(HERE, "logs", MAP)
OUT = os.path.join(HERE, "out", MAP)
RUNS = ("ppo", "ppo_aux")
LABEL = {"ppo": "PPO", "ppo_aux": "PPO + physical aux"}
COLOR = {"ppo": "#f47230", "ppo_aux": "#257de0"}   # validated categorical slots 2 and 1
OUTCOME_COLOR = {"success": "#00b894", "collision": "#f2a600", "tilt": "#6a4ce2", "timeout": "#b5b5b5"}
SEED_POOL = 0                                     # RNG seed for every subsample in the analyses
TILT_DEG = 30.0                                   # env tilt limit (test.py)
PHYS = ["clr_left", "clr_front", "clr_right", "rough_left", "rough_centre", "rough_right"]


def out_dir():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def log_files():
    """{(run, seed): path} for every log of this MAP."""
    files = {}
    for p in sorted(glob.glob(os.path.join(LOGS, "*_s*.npz"))):
        run, seed = os.path.basename(p)[:-4].rsplit("_s", 1)
        if run in RUNS:
            files[(run, int(seed))] = p
    if not files:
        sys.exit(f"no logs in {LOGS}: run `MAP={MAP} python3 analysis/collect.py` first (Gazebo up)")
    return files


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def seeds(files, run):
    return sorted(s for r, s in files if r == run)


# ---------------------------------------------------------------- encoders (offline)
def load_encoder(run, seed):
    """Frozen features extractor of a trained model: obs dict -> z (64)."""
    import torch
    from stable_baselines3 import PPO
    m = PPO.load(os.path.join(ROOT, "models", f"best_{run}_s{seed}.zip"), device="cpu")
    enc = m.policy.features_extractor.eval()

    @torch.no_grad()
    def f(depth, lidar, prop, batch=2048):
        out = []
        for i in range(0, len(lidar), batch):
            x = {"depth": torch.as_tensor(depth[i:i + batch], dtype=torch.float32),
                 "lidar": torch.as_tensor(lidar[i:i + batch], dtype=torch.float32),
                 "prop": torch.as_tensor(prop[i:i + batch], dtype=torch.float32)}
            out.append(enc(x).numpy())
        return np.concatenate(out)
    return f


def shared_pool(files, per_log=None):
    """Same set of states for every encoder: an equal number of saved observations from every log
    (both runs, all seeds), so that no encoder is tested only on the states its own policy visits.
    Returns dict of arrays (depth, lidar, prop, phys_now, phys_fut, tilt_now, tilt_fut, fail_in, ep, src)."""
    logs = {k: load(p) for k, p in files.items()}
    n = min(len(d["obs_idx"]) for d in logs.values())
    per_log = min(per_log or n, n)
    rng = np.random.RandomState(SEED_POOL)
    keys = ("phys_now", "phys_fut", "tilt_now", "tilt_fut", "steps_to_end", "fail_type")
    pool = {k: [] for k in ("depth", "lidar", "prop", "group") + keys}
    for j, ((run, seed), d) in enumerate(sorted(logs.items())):
        pick = np.sort(rng.choice(len(d["obs_idx"]), per_log, replace=False))
        step = d["obs_idx"][pick]                       # rows of the per-step arrays
        pool["depth"].append(d["obs_depth"][pick].astype(np.float32))
        pool["lidar"].append(d["obs_lidar"][pick].astype(np.float32))
        pool["prop"].append(d["obs_prop"][pick].astype(np.float32))
        for k in keys:
            pool[k].append(d[k][step])
        pool["group"].append(j * 10_000 + d["ep"][step])  # one group per (log, episode) for CV splits
    return {k: np.concatenate(v) for k, v in pool.items()}


# ---------------------------------------------------------------- stats
def mean_sd(x):
    x = np.asarray(x, float)
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def welch(a, b):
    """Welch t-test p (two-sided) and Cohen's d (b - a) over seeds."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    p = float(stats.ttest_ind(b, a, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else float("nan")
    s = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else float("nan")
    return p, float((b.mean() - a.mean()) / s) if s and s > 0 else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(x, y):
    """Exact two-sided McNemar p for paired 0/1 arrays; returns (p, n_x_only, n_y_only)."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, b, c


def fmt_p(p):
    return "n/a" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


# ---------------------------------------------------------------- plotting
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
        "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "lines.linewidth": 2})
    return plt


def save(fig, name):
    d = out_dir()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"))
    print("[fig]", os.path.join(d, name + ".png"))


def write_table(name, rows):
    """rows: list of dicts -> CSV + Markdown (for the paper draft)."""
    import csv
    d = out_dir()
    with open(os.path.join(d, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    open(os.path.join(d, name + ".md"), "w").write("\n".join(md) + "\n")
    print("[table]", os.path.join(d, name + ".md"))
    print("\n".join(md))


def bars_by_run(ax, names, vals, ylabel, title=None):
    """Grouped bars: one group per name, PPO vs PPO+aux, mean +- SD over seeds, seed dots on top.
    vals: {run: (n_names, n_seeds) array}."""
    x = np.arange(len(names))
    w = 0.38
    for i, run in enumerate(RUNS):
        v = np.asarray(vals[run], float)
        m, s = np.nanmean(v, 1), np.nanstd(v, 1, ddof=1)
        pos = x + (i - 0.5) * w
        ax.bar(pos, m, w * 0.92, color=COLOR[run], label=LABEL[run], yerr=s,
               error_kw=dict(ecolor="#191919", elinewidth=0.8, capsize=2))
        for k in range(v.shape[1]):
            ax.scatter(pos, v[:, k], s=8, color="#191919", alpha=0.45, zorder=3, linewidths=0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


def pool_with_z(per_log=None):
    """shared_pool() plus z of every encoder on those same states: pool["z"][(run, seed)] -> (N, 64).
    Cached in analysis/out/<MAP>/pool_cache.npz (delete it after re-running collect.py)."""
    files = log_files()
    cache = os.path.join(out_dir(), "pool_cache.npz")
    tag = ",".join(f"{r}_s{s}" for r, s in sorted(files))
    if os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as f:
            if str(f["tag"]) == tag:
                pool = {k: f[k] for k in f.files if not k.startswith("z__") and k != "tag"}
                pool["z"] = {(k[3:].rsplit("_s", 1)[0], int(k.rsplit("_s", 1)[1])): f[k]
                             for k in f.files if k.startswith("z__")}
                return files, pool
    pool = shared_pool(files, per_log)
    pool["z"] = {k: load_encoder(*k)(pool["depth"], pool["lidar"], pool["prop"]) for k in sorted(files)}
    save_d = {k: v for k, v in pool.items() if k not in ("z", "depth")}   # depth is big and not needed again
    save_d.update({f"z__{r}_s{s}": v for (r, s), v in pool["z"].items()})
    np.savez_compressed(cache, tag=tag, **save_d)
    pool.pop("depth")
    print(f"[pool] {len(pool['lidar'])} shared states x {len(files)} encoders")
    return files, pool


def legend_top(fig):
    """One legend for the two models, centred above all panels."""
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLOR[r], label=LABEL[r]) for r in RUNS], loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(RUNS), frameon=False)
