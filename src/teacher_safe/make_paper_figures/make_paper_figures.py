#!/usr/bin/env python3
"""Result figures of the PhyAux paper (MARSS, IEEE two-column), PhyAux vs PPO.

Inputs (phygra repo, branch results-dec12, folder src/teacher_safe):
  results_analysis/out/table2_paired_success.csv, table3_per_seed_success.csv, table4_failure_modes.csv
  analysis/out/map4/table_a2_probes.csv, table_a4_geometry.csv
  analysis/logs/map4/*.npz                                   (behaviour panels)
Outputs: fig_navigation.png, fig_latent.png (600 dpi, drawn at the printed size, serif text like IEEE)
Usage:   python3 make_paper_figures.py <teacher_safe dir> <output dir>
The method figure is made by make_method_figure.py (editable .vsdx / .drawio + .png).
"""
import sys, os, re, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
C = {"ppo": "#f47230", "aux": "#257de0"}           # categorical slots 2 and 1 (validated, CVD-safe)
NAME = {"ppo": "PPO", "aux": "PhyAux (ours)"}
INK, INK2, GRID = "#1a1a1a", "#555555", "#e6e6e6"
PAGE = 7.16                                          # IEEE text width (in)
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlepad": 4, "savefig.dpi": 600, "lines.solid_capstyle": "butt"})
ERR = dict(lw=0.7, capsize=1.8, capthick=0.7, ecolor=INK)


def ms(s):
    m, sd = re.findall(r"[-+]?\d*\.\d+|\d+", str(s))[:2]
    return float(m), float(sd)


def ci(s):
    v = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(s))]
    return v[0], v[1], v[2]


def ygrid(ax):
    ax.yaxis.grid(True, lw=0.5, color=GRID); ax.set_axisbelow(True)


def label(ax, s):
    ax.set_title(s, color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def dots(ax, x, v, rng):
    ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=6, facecolor="white", edgecolor=INK,
               linewidth=0.45, zorder=4)


# ---------------------------------------------------------------- navigation outcomes
def fig_navigation():
    seeds = pd.read_csv(os.path.join(TS, "results_analysis/out/table3_per_seed_success.csv"))
    seeds = seeds[seeds["Seed"].astype(str).str.fullmatch(r"\d+")]
    paired = pd.read_csv(os.path.join(TS, "results_analysis/out/table2_paired_success.csv")).set_index("Map")
    fail = pd.read_csv(os.path.join(TS, "results_analysis/out/table4_failure_modes.csv"))
    maps = ["Map 1", "Map 2", "Map 3", "Map 4"]

    fig = plt.figure(figsize=(PAGE, 1.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.75, 1, 1, 1], wspace=0.32, left=0.06, right=0.995)
    ax = fig.add_subplot(gs[0])
    rng = np.random.RandomState(0)
    xs, bw = np.arange(5), 0.36
    ax.axvspan(3.55, 4.45, color="#f3f3f3", zorder=0, lw=0)
    for key, meth, off in (("ppo", "PPO", -bw / 2 - 0.01), ("aux", "PPO+aux", bw / 2 + 0.01)):
        d = seeds[seeds["Method"] == meth]
        vals = [d[m].astype(float).values for m in maps] + [d["Mean over maps"].astype(float).values]
        mean = np.array([v.mean() for v in vals]); sd = np.array([v.std(ddof=1) for v in vals])
        ax.bar(xs + off, mean, bw, color=C[key], yerr=sd, error_kw=ERR, zorder=2)
        for i, v in enumerate(vals):
            dots(ax, xs[i] + off, v, rng)
    ax.set_xticks(xs); ax.set_xticklabels(["Map 1", "Map 2", "Map 3", "Map 4", "Mean"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100]); ygrid(ax)
    ax.set_xlim(-0.55, 4.55)
    label(ax, "(a) Success rate (mean ± SD, dots = seeds)")

    rows = maps + ["Pooled"]
    panels = [("(b) Δ success (pp)", paired["Δ success pp [95% CI]"], +1),
              ("(c) Δ collision (pp)", fail[fail.Outcome.str.startswith("collision")].set_index("Map")["Δ pp [95% CI]"], -1),
              ("(d) Δ tilt (pp)", fail[fail.Outcome.str.startswith("tilt")].set_index("Map")["Δ pp [95% CI]"], -1)]
    for j, (title, ser, good) in enumerate(panels):
        a = fig.add_subplot(gs[j + 1])
        valid = [r for r in rows if not (j == 2 and r == "Map 3")]
        lo_all = min(ci(ser[r])[1] for r in valid); hi_all = max(ci(ser[r])[2] for r in valid)
        span = hi_all - lo_all
        xmin, xmax = min(lo_all, 0) - 0.12 * span, max(hi_all, 0) + 0.12 * span
        a.axvspan(0, xmax if good > 0 else xmin, color="#edf4fd", lw=0, zorder=0)
        a.axhline(0.5, color=GRID, lw=0.6)
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            if r not in valid:
                a.text((xmin + xmax) / 2, y, "no tilt events", fontsize=6.8, color=INK2, ha="center",
                       va="center", style="italic")
                continue
            m, lo, hi = ci(ser[r])
            sig = (lo > 0 or hi < 0)
            col = C["aux"] if m * good > 0 else INK2
            a.plot([lo, hi], [y, y], color=col, lw=1.3 if r == "Pooled" else 1.0, zorder=3)
            a.plot(m, y, marker="D" if r == "Pooled" else "o", ms=4.6 if r == "Pooled" else 3.6, zorder=4,
                   mfc=col if sig else "white", mec=col, mew=0.9)
        a.axvline(0, color=INK2, lw=0.7, zorder=2)
        a.set_xlim(xmin, xmax); a.set_ylim(-0.75, len(rows) - 0.4)
        a.set_yticks(range(len(rows))); a.set_yticklabels(rows[::-1] if j == 0 else [])
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.xaxis.grid(True, lw=0.5, color=GRID); a.set_axisbelow(True)
        label(a, title)
        if good > 0:
            a.text(xmax, -0.72, "favours PhyAux →", fontsize=6.5, color=C["aux"], ha="right", va="bottom")
        else:
            a.text(xmin, -0.72, "← favours PhyAux", fontsize=6.5, color=C["aux"], ha="left", va="bottom")
    h = [Patch(color=C["ppo"], label=NAME["ppo"]), Patch(color=C["aux"], label=NAME["aux"]),
         Line2D([], [], color=INK2, marker="o", mfc=INK2, ms=3.6, lw=1, label="Paired Δ, 95% CI excludes 0"),
         Line2D([], [], color=INK2, marker="o", mfc="white", ms=3.6, lw=1, label="95% CI includes 0")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.53, 0.99), ncol=4, frameon=False,
               handlelength=1.4, columnspacing=1.6)
    save(fig, "fig_navigation")


# ---------------------------------------------------------------- representation and behaviour
def behaviour():
    files = sorted(glob.glob(os.path.join(TS, "analysis/logs/map4/*.npz")))
    logs = {os.path.basename(f)[:-4]: np.load(f) for f in files}
    rough_all = np.concatenate([d["phys_now"][:, 4] for d in logs.values()])
    rough_hi = float(np.nanpercentile(rough_all, 90))
    edges = np.linspace(0.3, 2.5, 12)
    curves, rtime = {"ppo": [], "aux": []}, {"ppo": [], "aux": []}
    for name, d in logs.items():
        key = "aux" if name.startswith("ppo_aux") else "ppo"
        clr, rough, v = d["phys_now"][:, 1], d["phys_now"][:, 4], d["v_cmd"]
        idx = np.digitize(clr, edges) - 1
        curves[key].append([np.nanmean(v[idx == b]) if (idx == b).sum() >= 20 else np.nan
                            for b in range(len(edges) - 1)])
        rtime[key].append(100 * np.nanmean(rough > rough_hi))
    return edges, curves, rtime


def stars(p):
    p = float(str(p).replace("<", ""))
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def fig_latent():
    pr = pd.read_csv(os.path.join(TS, "analysis/out/map4/table_a2_probes.csv"))
    geo = pd.read_csv(os.path.join(TS, "analysis/out/map4/table_a4_geometry.csv"))
    pr = pr[pr["seen by aux loss"] == "no"].reset_index(drop=True)
    lab = {"clearance L +1s": "$c^{L}$", "clearance F +1s": "$c^{F}$", "clearance R +1s": "$c^{R}$",
           "roughness L +1s": "$r^{L}$", "roughness C +1s": "$r^{C}$", "roughness R +1s": "$r^{R}$",
           "tilt now": "now", "tilt +1s": "+1 s"}
    AUX = "PPO + physical aux"

    fig = plt.figure(figsize=(PAGE, 1.95))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.2, 0.72, 0.72, 1.2], wspace=0.6, left=0.06, right=0.995)

    a = fig.add_subplot(gs[0])
    x = np.arange(len(pr)) + np.array([0, 0, 0, 0.35, 0.35, 0.35, 0.7, 0.7])
    bw = 0.38
    for key, col, off in (("ppo", "PPO", -bw / 2 - 0.01), ("aux", AUX, bw / 2 + 0.01)):
        m = np.array([ms(s) for s in pr[col]])
        a.bar(x + off, m[:, 0], bw, yerr=m[:, 1], color=C[key], error_kw=ERR, zorder=2)
    for i in range(len(pr)):
        top = max(sum(ms(pr.loc[i, "PPO"])), sum(ms(pr.loc[i, AUX]))) + 0.008
        s = stars(pr.loc[i, "Welch p"])
        a.text(x[i], top, s, ha="center", va="bottom", fontsize=7 if s != "n.s." else 6.3,
               color=INK if s != "n.s." else INK2)
    a.set_xticks(x); a.set_xticklabels([lab[t] for t in pr["target"]]); a.tick_params(axis="x", length=0)
    for xc, txt in ((x[1], "clearance"), (x[4], "roughness"),
                    ((x[6] + x[7]) / 2, "body tilt")):
        a.text(xc, -0.2, txt, ha="center", va="top", fontsize=7, color=INK2, transform=a.get_xaxis_transform())
    a.set_ylim(0.4, 0.82); a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8]); ygrid(a)
    a.set_ylabel("Probe $R^2$ (held-out)")
    label(a, "(a) Physics never used as a training target")

    b = fig.add_subplot(gs[1])
    row = geo[geo.measure.str.startswith("RSA with future")].iloc[0]
    for k, (key, col) in enumerate((("ppo", "PPO"), ("aux", AUX))):
        m, sd = ms(row[col])
        b.bar(k, m, 0.62, yerr=sd, color=C[key], error_kw=ERR, zorder=2)
        b.text(k, m + sd + 0.012, f"{m:.2f}", ha="center", fontsize=7, color=INK)
    b.set_xticks([0, 1]); b.set_xticklabels(["PPO", "PhyAux"], fontsize=7); b.tick_params(axis="x", length=0)
    b.set_ylim(0, 0.45); b.set_yticks([0, 0.1, 0.2, 0.3, 0.4]); ygrid(b); b.set_xlim(-0.6, 1.6)
    b.set_ylabel("RSA with future state")
    label(b, "(b) Geometry")

    edges, curves, rtime = behaviour()
    c = fig.add_subplot(gs[2])
    rng = np.random.RandomState(1)
    for k, key in enumerate(("ppo", "aux")):
        v = np.array(rtime[key])
        c.bar(k, v.mean(), 0.62, yerr=v.std(ddof=1), color=C[key], error_kw=ERR, zorder=2)
        dots(c, k, v, rng)
        c.text(k, max(v.max(), v.mean() + v.std(ddof=1)) + 0.8, f"{v.mean():.1f}", ha="center", fontsize=7,
               color=INK)
    c.set_xticks([0, 1]); c.set_xticklabels(["PPO", "PhyAux"], fontsize=7); c.tick_params(axis="x", length=0)
    c.set_ylim(0, 20); ygrid(c); c.set_xlim(-0.6, 1.6)
    c.set_ylabel("Time on rough ground (%)")
    label(c, "(c) Route")

    d = fig.add_subplot(gs[3])
    xc = (edges[1:] + edges[:-1]) / 2
    for key in ("ppo", "aux"):
        arr = np.array(curves[key])
        m, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
        d.fill_between(xc, m - sd, m + sd, color=C[key], alpha=0.13, lw=0)
        d.plot(xc, m, color=C[key], lw=1.4, marker="o", ms=2.6, mec="white", mew=0.4)
    d.axvline(0.3, color=INK2, lw=0.6, ls=(0, (3, 2)))
    d.text(0.36, 0.5, "collision\nradius", fontsize=6.5, color=INK2, va="top", linespacing=1.0)
    d.text(2.45, 0.43, "PPO", color=C["ppo"], fontsize=7.5, ha="right", va="bottom")
    d.text(2.45, 0.30, "PhyAux", color=C["aux"], fontsize=7.5, ha="right", va="top")
    d.set_xlabel("Front clearance $c^{F}_t$ (m)", labelpad=1)
    d.set_ylabel("Speed command (m/s)")
    d.set_xlim(0.2, 2.55); d.set_ylim(0.05, 0.52); ygrid(d)
    label(d, "(d) Speed near obstacles")
    h = [Patch(color=C["ppo"], label=NAME["ppo"]), Patch(color=C["aux"], label=NAME["aux"])]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False,
               handlelength=1.2, columnspacing=1.6)
    save(fig, "fig_latent")


fig_navigation(); fig_latent()
print("done ->", OUT)
