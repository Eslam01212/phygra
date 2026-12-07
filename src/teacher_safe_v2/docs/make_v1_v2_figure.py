#!/usr/bin/env python3
"""Figure: what changed from teacher_safe (v1) to teacher_safe_v2. Writes v1_vs_v2.png / .pdf next to this file.
Panels are schematic (illustrative numbers, not results)."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle, Wedge

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
GREY, BLUE, ORANGE, RED, GREEN, INK = "#9aa0a6", "#2f6db5", "#e07b28", "#c0392b", "#2e8b57", "#222222"
OUT = os.path.dirname(os.path.abspath(__file__))


def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def clean(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def aux_v1(ax):
    clean(ax)
    for k, x in enumerate((0.03, 0.52)):
        box(ax, x, 0.55, 0.26, 0.22, "PPO update\n(policy Adam)", "#e8f0fb", BLUE)
        box(ax, x + 0.28, 0.55, 0.17, 0.22, "aux\n32 steps", "#fdeee2", ORANGE)
    ax.text(0.5, 0.33, "aux loss trained AFTER each rollout,\nwith its own optimizer (lr 1e-4)",
            ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.1, "z changes under the actor/critic between updates", ha="center", fontsize=7.5,
            color=RED, style="italic")


def aux_v2(ax):
    clean(ax)
    xs = np.linspace(0.03, 0.81, 5)
    for x in xs:
        box(ax, x, 0.55, 0.16, 0.22, "$L_{PPO}$\n+0.5 $L_{aux}$", "#e8f0fb", BLUE, fs=7.5)
    ax.text(0.5, 0.33, "aux loss added to EVERY PPO minibatch,\nsame Adam, same gradient clipping",
            ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.1, "one objective: z is shaped smoothly", ha="center", fontsize=7.5,
            color=GREEN, style="italic")


def risk(ax, v2):
    rng = np.random.default_rng(0)
    d = np.concatenate([rng.normal(1.3, 0.35, 4000), rng.normal(0.55, 0.12, 1200)])   # worst front clearance
    ax.hist(d, bins=60, color="#d9dde2", edgecolor="white", lw=0.3, density=True)
    mean, q10 = d.mean(), np.quantile(d, 0.1)
    ax.axvline(0.45, color=RED, lw=1, ls=":")
    ax.text(0.43, ax.get_ylim()[1] * 0.92, "stop\nline", color=RED, fontsize=7, ha="right", va="top")
    if v2:
        ax.axvline(q10, color=GREEN, lw=1.8)
        ax.text(q10 + 0.04, ax.get_ylim()[1] * 0.75, "predicts 10% quantile\n(the bad case)",
                color=GREEN, fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
        ax.set_title("pinball (quantile) loss", fontsize=8.5, color=INK)
    else:
        ax.axvline(mean, color=ORANGE, lw=1.8)
        ax.text(mean + 0.04, ax.get_ylim()[1] * 0.75, "predicts the mean\n(too optimistic)",
                color=ORANGE, fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
        ax.set_title("MSE loss", fontsize=8.5, color=INK)
    ax.set_xlabel("worst front clearance in the next 1 s (m)", fontsize=7.5)
    ax.set_yticks([]); ax.set_xlim(0, 2.4)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def shield(ax, v2):
    clean(ax)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0.38, 0.72), 0.24, 0.12, fc="#7f8c8d", ec="none"))     # obstacle ahead
    ax.add_patch(Rectangle((0.82, 0.30), 0.12, 0.36, fc="#7f8c8d", ec="none"))     # obstacle right
    ax.text(0.5, 0.88, "obstacle", ha="center", fontsize=7)
    ax.add_patch(Wedge((0.5, 0.3), 0.33, 60, 120, fc="#fbe3e0", ec="none", alpha=0.8))
    ax.add_patch(Circle((0.5, 0.3), 0.06, fc=INK, ec="none"))
    ax.add_patch(FancyArrowPatch((0.5, 0.3), (0.5, 0.52), arrowstyle="-|>", mutation_scale=10,
                                 color=GREY, lw=1.2, ls="--"))
    ax.text(0.53, 0.47, "policy", fontsize=7, color=GREY)
    if v2:
        ax.add_patch(FancyArrowPatch((0.46, 0.35), (0.2, 0.47), arrowstyle="-|>", mutation_scale=12,
                                     color=GREEN, lw=2, connectionstyle="arc3,rad=0.3"))
        ax.text(0.02, 0.1, "slow down AND turn to the freer side\n(+ drift to smoother ground)",
                fontsize=7.5, color=GREEN)
    else:
        ax.add_patch(FancyArrowPatch((0.5, 0.36), (0.5, 0.43), arrowstyle="-|>", mutation_scale=12,
                                     color=ORANGE, lw=2.2))
        ax.text(0.02, 0.1, "only slows down: robot stalls\nin front of it (timeouts)", fontsize=7.5, color=ORANGE)


fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.12, left=0.17, right=0.98, top=0.93, bottom=0.04)
rows = ["Aux loss\n(ppo_aux)", "Risk head\n(shield input)", "Shield action\n(ppo_aux_shield)"]
for r, (f1, f2) in enumerate(((aux_v1, aux_v2), (lambda a: risk(a, False), lambda a: risk(a, True)),
                               (lambda a: shield(a, False), lambda a: shield(a, True)))):
    a1, a2 = fig.add_subplot(gs[r, 0]), fig.add_subplot(gs[r, 1])
    f1(a1); f2(a2)
    fig.text(0.015, 1 - (0.07 + r * 0.31 + 0.13), rows[r], fontsize=9, weight="bold", va="center")
fig.text(0.34, 0.965, "teacher_safe (v1)", ha="center", fontsize=11, weight="bold", color=ORANGE)
fig.text(0.79, 0.965, "teacher_safe_v2", ha="center", fontsize=11, weight="bold", color=GREEN)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"v1_vs_v2.{ext}"), dpi=300)
print("saved", OUT)
