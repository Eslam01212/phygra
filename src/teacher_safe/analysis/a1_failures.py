#!/usr/bin/env python3
"""Analysis 1: how ppo and ppo_aux fail, and how they drive near danger.

Part A (works now, from results/episodes_<map>.csv written by test.py, every map found):
    table_a1_outcomes      success / collision / tilt / timeout with 95% CI, seed SD, paired McNemar p
    table_a1_paired        paired (seed, goal) episodes that only one model solves, per map
    fig_a1_outcomes        stacked outcome bars per map
Part B (needs analysis/logs/<MAP>/ from collect.py):
    fig_a1_behaviour       commanded speed vs front clearance, and vs centre roughness (mean +- SD over seeds)
    table_a1_behaviour     share of time in danger, speed in danger, speed in the last second before a crash

    python3 analysis/a1_failures.py
"""
import os, glob, csv
import numpy as np
from common import (RUNS, LABEL, COLOR, OUTCOME_COLOR, ROOT, LOGS, MAP, style, save, write_table, wilson,
                    mcnemar, fmt_p, mean_sd, welch, load, log_files, seeds)

OUTCOMES = ("success", "collision", "tilt", "timeout")
DANGER_CLR = 0.6          # m, front clearance below this = obstacle close (collision distance is 0.3 m)


def read_episodes():
    maps = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "episodes_map*.csv"))):
        m = os.path.basename(p)[9:-4]
        rows = [r for r in csv.DictReader(open(p)) if r["run"] in RUNS]
        if rows:
            maps[m] = rows
    return maps


def part_a():
    maps = read_episodes()
    if not maps:
        print("[a1] no results/episodes_map*.csv")
        return
    t_out, t_pair = [], []
    for m, rows in maps.items():
        key = {run: {(r["seed"], r["goal"]): r for r in rows if r["run"] == run} for run in RUNS}
        common = sorted(set(key["ppo"]) & set(key["ppo_aux"]))
        for run in RUNS:
            rs = [key[run][k] for k in common]
            row = {"map": m, "model": LABEL[run], "episodes": len(rs)}
            for o in OUTCOMES:
                k = sum(int(r[o]) for r in rs)
                lo, hi = wilson(k, len(rs))
                row[o] = f"{100 * k / len(rs):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
            per_seed = [np.mean([int(key[run][c]["success"]) for c in common if c[0] == s])
                        for s in sorted({c[0] for c in common})]
            row["success seed SD"] = f"{100 * np.std(per_seed, ddof=1):.1f}"
            if run == "ppo_aux":
                for o in OUTCOMES:
                    p, _, _ = mcnemar([int(key["ppo_aux"][c][o]) for c in common], [int(key["ppo"][c][o]) for c in common])
                    row[o] += f" (p {fmt_p(p)})"
            t_out.append(row)
        p, aux_only, ppo_only = mcnemar([int(key["ppo_aux"][c]["success"]) for c in common],
                                        [int(key["ppo"][c]["success"]) for c in common])
        fixed = {o: sum(1 for c in common if int(key["ppo"][c][o]) and int(key["ppo_aux"][c]["success"]))
                 for o in ("collision", "tilt", "timeout")}
        t_pair.append({"map": m, "paired episodes": len(common), "solved by PPO+aux only": aux_only,
                       "solved by PPO only": ppo_only, "McNemar p": fmt_p(p),
                       "PPO collisions solved by PPO+aux": fixed["collision"],
                       "PPO tilts solved by PPO+aux": fixed["tilt"]})
    write_table("table_a1_outcomes", t_out)
    write_table("table_a1_paired", t_pair)

    plt = style()
    fig, ax = plt.subplots(figsize=(6.2, 0.75 + 0.62 * len(maps) * 2))
    ylab, y = [], 0
    for m, rows in reversed(list(maps.items())):     # first map on top
        for run in RUNS[::-1]:
            rs = [r for r in rows if r["run"] == run]
            left = 0.0
            for o in OUTCOMES:
                v = 100 * np.mean([int(r[o]) for r in rs])
                ax.barh(y, v, left=left, height=0.72, color=OUTCOME_COLOR[o], edgecolor="white", linewidth=1.5,
                        label=o if y == 0 else None)
                if v >= 6:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if o != "timeout" else "#191919")
                left += v
            ylab.append(f"{m}  {LABEL[run]}")
            y += 1
        y += 0.4
    ax.set_yticks([i + 0.4 * (i // 2) for i in range(len(ylab))])
    ax.set_yticklabels(ylab)
    ax.set_xlim(0, 100)
    ax.set_xlabel("episodes (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "fig_a1_outcomes")


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    return np.array([np.nanmean(y[idx == b]) if (idx == b).sum() >= 20 else np.nan for b in range(len(edges) - 1)])


def part_b():
    if not glob.glob(os.path.join(LOGS, "*.npz")):
        print(f"[a1] part B skipped: no logs in {LOGS}")
        return
    files = log_files()
    logs = {k: load(p) for k, p in files.items()}
    rough_all = np.concatenate([d["phys_now"][:, 4] for d in logs.values()])
    rough_hi = float(np.nanpercentile(rough_all, 90))          # "rough ground" = top 10% of all steps
    clr_edges = np.linspace(0.3, 2.5, 12)
    r_edges = np.linspace(0, np.nanpercentile(rough_all, 99), 12)
    curves = {run: {"clr": [], "rough": []} for run in RUNS}
    stats = {run: {k: [] for k in ("danger_time", "v_danger", "v_free", "rough_time", "v_rough", "v_crash")}
             for run in RUNS}
    for (run, seed), d in sorted(logs.items()):
        clr, rough, v = d["phys_now"][:, 1], d["phys_now"][:, 4], d["v_cmd"]
        curves[run]["clr"].append(binned(clr, v, clr_edges))
        curves[run]["rough"].append(binned(rough, v, r_edges))
        dang, rgh = clr < DANGER_CLR, rough > rough_hi
        s = stats[run]
        s["danger_time"].append(100 * dang.mean())
        s["v_danger"].append(v[dang].mean())
        s["v_free"].append(v[clr > 1.5].mean())
        s["rough_time"].append(100 * np.nanmean(rgh))
        s["v_rough"].append(v[rgh].mean())
        crash = (d["fail_type"] == 1) | (d["fail_type"] == 2)
        s["v_crash"].append(v[crash & (d["steps_to_end"] < 10)].mean() if (crash & (d["steps_to_end"] < 10)).any() else np.nan)

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, edges, xl in ((axes[0], "clr", clr_edges, "front clearance (m)"),
                               (axes[1], "rough", r_edges, "centre roughness (m)")):
        xc = (edges[1:] + edges[:-1]) / 2
        for run in RUNS:
            c = np.array(curves[run][key])
            m, sd = np.nanmean(c, 0), np.nanstd(c, 0)
            ax.plot(xc, m, color=COLOR[run], label=LABEL[run], marker="o", markersize=3)
            ax.fill_between(xc, m - sd, m + sd, color=COLOR[run], alpha=0.18, linewidth=0)
        ax.set_xlabel(xl)
        ax.set_ylabel("commanded speed (m/s)")
    axes[0].axvline(0.3, color="#666666", linewidth=0.8, linestyle="--")
    axes[0].text(0.32, axes[0].get_ylim()[1] * 0.97, "collision", fontsize=7, color="#666666", va="top")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("a  speed near obstacles", loc="left")
    axes[1].set_title("b  speed on rough ground", loc="left")
    fig.tight_layout()
    save(fig, "fig_a1_behaviour")

    names = {"danger_time": f"time with front clearance < {DANGER_CLR} m (%)", "v_danger": "speed there (m/s)",
             "v_free": "speed with clearance > 1.5 m (m/s)", "rough_time": "time on rough ground (%)",
             "v_rough": "speed on rough ground (m/s)", "v_crash": "speed in last 1 s before collision/tilt (m/s)"}
    rows = []
    for k, name in names.items():
        a, b = np.array(stats["ppo"][k]), np.array(stats["ppo_aux"][k])
        p, dd = welch(a[np.isfinite(a)], b[np.isfinite(b)])
        rows.append({"measure": name, LABEL["ppo"]: "%.3f ± %.3f" % mean_sd(a[np.isfinite(a)]),
                     LABEL["ppo_aux"]: "%.3f ± %.3f" % mean_sd(b[np.isfinite(b)]), "Welch p": fmt_p(p),
                     "Cohen d": f"{dd:.2f}"})
    rows.append({"measure": f"rough ground = centre roughness > {rough_hi:.3f} m (90th pct)", LABEL["ppo"]: "",
                 LABEL["ppo_aux"]: "", "Welch p": "", "Cohen d": ""})
    write_table("table_a1_behaviour", rows)


if __name__ == "__main__":
    part_a()
    part_b()
