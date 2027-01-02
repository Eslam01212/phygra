#!/usr/bin/env python3
"""Compare v1 (teacher_safe), v2 and v3 from their results/episodes_<MAP>.csv files. No Gazebo needed.

    python3 compare.py            # writes results/compare.txt and results/compare.png (needs pandas, matplotlib)

Per (version, map, run): mean +- SD over seeds of success / collision / tilt / timeout / crash, and paired
exact McNemar tests on the same (seed, goal) episodes. Note: plain ppo is the same model in every version,
yet about 16% of its episodes change outcome between two test runs (Gazebo is not deterministic):
differences of a few points are noise, and p-values that pool 300 episodes from 3 seeds are optimistic.
"""
import os, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
VERSIONS = {"v1": "../teacher_safe", "v2": "../teacher_safe_v2", "v3": "."}
MAPS = ("map1", "map2")
RUNS = ["ppo", "ppo_aux", "ppo_aux_shield", "ppo_aux_shield_raw"]
COL = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
OUT = ["success", "collision", "tilt", "timeout"]
OC = ["#008a17", "#ec4647", "#f2a600", "#9e9e9e"]


def load():
    parts = []
    for v, d in VERSIONS.items():
        for m in MAPS:
            f = os.path.join(HERE, d, "results", f"episodes_{m}.csv")
            if os.path.exists(f):
                parts.append(pd.read_csv(f).assign(ver=v, map=m))
    df = pd.concat(parts, ignore_index=True)
    df["crash"] = df["collision"] + df["tilt"]
    return df


def mcnemar(a, b, key):
    m = a.merge(b, on=["seed", "goal"])
    x, y = m[key + "_x"], m[key + "_y"]
    n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n, k = n10 + n01, min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p


def table(df):
    lines = []
    for (v, m), g in df.groupby(["ver", "map"]):
        lines.append(f"\n=== {v} {m} (mean +- SD over seeds, %) ===")
        for run in RUNS:
            h = g[g.run == run]
            if h.empty:
                continue
            ps = h.groupby("seed")[OUT + ["crash"]].mean() * 100
            cells = "  ".join(f"{c} {ps[c].mean():5.1f} +- {ps[c].std(ddof=1):4.1f}" for c in ps)
            lines.append(f"{run:20s} {cells}   per-seed success {ps['success'].round().astype(int).tolist()}")
        for a, b in [("ppo_aux", "ppo"), ("ppo_aux_shield", "ppo"), ("ppo_aux_shield", "ppo_aux"),
                     ("ppo_aux_shield", "ppo_aux_shield_raw")]:
            A, B = g[g.run == a], g[g.run == b]
            if A.empty or B.empty:
                continue
            s, c = mcnemar(A, B, "success"), mcnemar(A, B, "crash")
            lines.append(f"  {a} vs {b}: success {s[0]} wins / {s[1]} losses p={s[2]:.4f} | "
                         f"crash {c[0]} more / {c[1]} fewer p={c[2]:.4f}")
    for m in MAPS:
        for run in RUNS:
            base = df[(df.ver == "v1") & (df["map"] == m) & (df.run == run)]
            for v in ("v2", "v3"):
                new = df[(df.ver == v) & (df["map"] == m) & (df.run == run)]
                if len(base) and len(new):
                    s = mcnemar(new, base, "success")
                    lines.append(f"{m} {run}: {v} vs v1 success {s[0]} wins / {s[1]} losses p={s[2]:.4f}")
    return "\n".join(lines)


def figure(df, path):
    sets = [(v, m) for m in MAPS for v in VERSIONS if len(df[(df.ver == v) & (df["map"] == m)])]
    fig, axs = plt.subplots(2, 1, figsize=(max(9, 3.3 * len(sets)), 9), gridspec_kw=dict(hspace=0.5))
    ax, w = axs[0], 0.19
    for gi, (v, m) in enumerate(sets):
        g = df[(df.ver == v) & (df["map"] == m)]
        for ri, run in enumerate(RUNS):
            ps = g[g.run == run].groupby("seed").success.mean()
            if ps.empty:
                continue
            x, sd = gi + (ri - 1.5) * w, (ps.std(ddof=1) if len(ps) > 1 else 0.0)
            ax.bar(x, ps.mean(), w * 0.86, color=COL[ri], alpha=0.85, zorder=2)
            ax.errorbar(x, ps.mean(), sd, color="#191919", capsize=3, lw=1.2, zorder=3)
            ax.scatter([x] * len(ps), ps.values, s=22, color="white", edgecolor="#191919", lw=1, zorder=4)
            ax.text(x, max(ps.max(), ps.mean() + sd) + 0.025, f"{ps.mean() * 100:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([f"{v} · {m}" for v, m in sets], fontsize=11)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="#eee", zorder=0)
    ax.set_ylabel("success rate")
    ax.set_title("Success: bar = mean of seeds, line = ±1 SD, dots = each seed", loc="left", fontsize=11)
    ax.legend(handles=[Patch(color=c, label=r) for r, c in zip(RUNS, COL)], ncol=4, frameon=False, fontsize=9)
    ax = axs[1]
    xs, labels, x = [], [], 0
    for v, m in sets:
        g = df[(df.ver == v) & (df["map"] == m)]
        start = x
        for run in RUNS:
            h = g[g.run == run]
            if h.empty:
                continue
            b = 0
            for o, c in zip(OUT, OC):
                val = h[o].mean()
                ax.bar(x, val, 0.8, bottom=b, color=c, edgecolor="white", lw=1.5)
                if val > 0.06:
                    ax.text(x, b + val / 2, f"{val * 100:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if o != "timeout" else "#191919")
                b += val
            labels.append(run.replace("ppo_aux_", "aux+").replace("ppo_aux", "aux"))
            xs.append(x)
            x += 1
        ax.text((start + x - 1) / 2, 1.04, f"{v} · {m}", ha="center", fontsize=11, fontweight="bold")
        x += 0.8
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=20)
    ax.set_ylim(0, 1.1)
    ax.set_title("How episodes end (pooled over seeds, %)", loc="left", fontsize=11, pad=22)
    ax.legend(handles=[Patch(color=c, label=o) for o, c in zip(OUT, OC)], ncol=4, frameon=False,
              loc="upper right", bbox_to_anchor=(1, 1.2), fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    df = load()
    txt = table(df)
    print(txt)
    open(os.path.join(HERE, "results", "compare.txt"), "w").write(txt + "\n")
    figure(df, os.path.join(HERE, "results", "compare.png"))
    print("\nwrote results/compare.txt and results/compare.png")
