#!/usr/bin/env python3
"""Figure: what changed from teacher_safe (v1) to teacher_safe_v2 (same style as docs/safety_shield_idea).
Writes teacher_safe_v2_changes.png / .pdf next to this file (or to OUT_DIR). Schematic, not results."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle, Wedge

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
INK, MUTED = "#111111", "#4a5568"
RED, RED_BG = "#c53030", "#fdf4f4"
GREEN, GREEN_BG = "#2f855a", "#effcf3"
BLUE, ORANGE, PURPLE, SLATE = "#2b6cb0", "#dd6b20", "#6b46c1", "#4a5568"
OUT = os.getenv("OUT_DIR", os.path.dirname(os.path.abspath(__file__)))

fig = plt.figure(figsize=(15, 10.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 10.6); ax.axis("off")


def box(x, y, w, h, text, ec, fc, fs=10, tc=INK, lw=2.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(x0, y0, x1, y1, c=SLATE, lw=2.2, rad=0.0, ms=16):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def panel(y, h, title, ec, fc):
    ax.add_patch(Rectangle((0.22, y), 14.56, h, fc=fc, ec=ec, lw=1.6, ls=(0, (4, 3))))
    ax.text(0.45, y + h - 0.32, title, fontsize=15, weight="bold", color=ec, va="center")


def column_titles(y):
    for x, t in ((2.55, "1 · Aux loss  (ppo_aux)"), (7.5, "2 · Risk head  (shield input)"),
                 (12.4, "3 · Shield action  (ppo_aux_shield)")):
        ax.text(x, y, t, ha="center", fontsize=11.5, weight="bold", color=INK)


def histogram(x0, y0, w, h, mark, color, label):
    rng = np.random.default_rng(0)
    d = np.concatenate([rng.normal(1.3, 0.35, 4000), rng.normal(0.55, 0.12, 1200)])
    cnt, edges = np.histogram(d, bins=40, range=(0, 2.4))
    sx, sy = w / 2.4, h / cnt.max()
    for c, e in zip(cnt, edges[:-1]):
        ax.add_patch(Rectangle((x0 + e * sx, y0), 0.06 * sx * 0.95, c * sy, fc="#cbd2d9", ec="none"))
    ax.plot([x0, x0 + w], [y0, y0], color=SLATE, lw=1.2)
    v = d.mean() if mark == "mean" else np.quantile(d, 0.1)
    ax.plot([x0 + 0.45 * sx] * 2, [y0, y0 + h], color=RED, lw=1.4, ls=":")
    ax.text(x0 + 0.45 * sx - 0.05, y0 + h * 1.02, "stop line", color=RED, fontsize=8.5, ha="right")
    ax.plot([x0 + v * sx] * 2, [y0, y0 + h * 1.05], color=color, lw=3)
    ax.text(x0 + v * sx + 0.1, y0 + h * 0.85, label, color=color, fontsize=9.5, va="top",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.text(x0 + w / 2, y0 - 0.3, "worst front clearance in the next 1 s (m)", ha="center", fontsize=8.5, color=MUTED)


def robot_scene(x, y, turn):
    ax.add_patch(Rectangle((x + 1.05, y + 1.75), 0.9, 0.3, fc="#a0aec0", ec=SLATE, lw=1))
    ax.add_patch(Rectangle((x + 2.45, y + 0.35), 0.3, 1.2, fc="#a0aec0", ec=SLATE, lw=1))
    ax.text(x + 1.5, y + 2.15, "obstacle", ha="center", fontsize=8.5, color=MUTED)
    ax.add_patch(Wedge((x + 1.5, y + 0.5), 1.15, 62, 118, fc="#dfe3f0", ec=PURPLE, lw=1.2))
    ax.add_patch(Circle((x + 1.5, y + 0.5), 0.2, fc=BLUE, ec=INK, lw=1.4))
    arrow(x + 1.5, y + 0.72, x + 1.5, y + 1.35, c="#a0aec0", lw=1.6, ms=12)
    ax.text(x + 1.58, y + 1.3, "policy", fontsize=8.5, color="#718096")
    if turn:
        arrow(x + 1.33, y + 0.62, x + 0.45, y + 1.15, c=GREEN, lw=3, rad=-0.35)
    else:
        arrow(x + 1.5, y + 0.72, x + 1.5, y + 0.98, c=ORANGE, lw=3, ms=12)


ax.text(7.5, 10.2, "teacher_safe_v2: what changed from teacher_safe (v1)", ha="center", fontsize=17, weight="bold")
ax.text(7.5, 9.8, "Same robot, reward, sensors, physics targets and test goals. Plain ppo is reused unchanged; "
        "only ppo_aux and the shield change.", ha="center", fontsize=11, color=MUTED)

# ---------------- A: v1
panel(5.15, 4.35, "A · teacher_safe (v1)", RED, RED_BG)
column_titles(8.75)
for k, x in enumerate((0.55, 2.55)):
    box(x, 7.25, 1.2, 0.9, "PPO\nupdate", BLUE, "#e3e8f2", fs=9.5)
    box(x + 1.3, 7.25, 0.65, 0.9, "aux\n×32", ORANGE, "#f6ece2", fs=9.5)
ax.text(2.55, 6.6, "aux loss trained AFTER each rollout,\nwith a 2nd optimizer (lr 1e-4)", ha="center", fontsize=10)
ax.text(2.55, 5.75, "z moves under the actor / critic\nbetween updates → 7% timeouts", ha="center", fontsize=10, color=RED)
histogram(5.5, 6.25, 4.0, 2.0, "mean", ORANGE, "MSE: predicts\nthe mean\n(too optimistic)")
ax.text(7.5, 5.45, "danger under-predicted about half the time", ha="center", fontsize=10, color=RED)
robot_scene(10.9, 6.1, turn=False)
ax.text(12.4, 5.75, "only slows down → stalls in front\nof the obstacle (15% timeouts, map2)",
        ha="center", fontsize=10, color=RED)

# ---------------- B: v2
panel(0.95, 4.0, "B · teacher_safe_v2", GREEN, GREEN_BG)
column_titles(4.2)
for x in np.linspace(0.55, 3.75, 4):
    box(x, 2.75, 0.8, 0.9, "$L_{PPO}$\n+0.5$L_{aux}$", BLUE, "#d6eaea", fs=9)
ax.text(2.55, 2.1, "aux loss added to EVERY PPO minibatch,\nsame Adam, same gradient clipping",
        ha="center", fontsize=10)
ax.text(2.55, 1.3, "one objective → z shaped smoothly", ha="center", fontsize=10, color=GREEN)
histogram(5.5, 1.75, 4.0, 2.0, "q10", GREEN, "quantile loss:\npredicts the bad\ncase (10%)")
ax.text(7.5, 1.05, "rough_max calibrated on the head's own output", ha="center", fontsize=10, color=GREEN)
robot_scene(10.9, 1.6, turn=True)
ax.text(12.4, 1.25, "slows down AND turns to the freer side\n(+ drifts to smoother ground: fewer tilts)",
        ha="center", fontsize=10, color=GREEN)

ax.text(0.45, 0.5, "Test (same seeds, same 100 goals, 2 maps):", fontsize=11.5, weight="bold", va="center")
ax.text(4.6, 0.5, "① ppo (reused)    ② ppo_aux v2    ③ ppo_aux_shield v2    ④ ppo_aux_shield_raw (same v2 shield, raw sensors)",
        fontsize=11, va="center")
ax.text(0.45, 0.15, "v2 helps if ② beats v1 ppo_aux (65.7% / 44.3%) with fewer timeouts, and ③ beats v1 shield "
        "(73.0% / 45.0%), mainly on map2.", fontsize=10, color=MUTED, va="center")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"teacher_safe_v2_changes.{ext}"), dpi=200)
print("saved", OUT)
