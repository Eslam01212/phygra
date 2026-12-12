#!/usr/bin/env python3
"""Analysis 2: what physics can be read linearly from z? (frozen encoders, no training of the models)

Every encoder (PPO and PPO+aux, all seeds) is probed on the SAME shared states (common.shared_pool), so the
comparison is not confounded by which states each policy visits. A ridge regression z -> target is fitted
and scored out of fold (5-fold, folds split by episode, so no episode is in train and test).

Targets the aux loss NEVER saw (the claim):
    clearance L/F/R and roughness L/C/R one second AHEAD (worst value over the next 1 s),
    body tilt now, and worst tilt over the next 1 s (degrees)
Targets the aux loss was trained on (sanity check only; PPO+aux is expected to win these):
    clearance L/F/R and roughness L/C/R now

Outputs analysis/out/<MAP>/fig_a2_probes.{png,pdf}, table_a2_probes.{csv,md}

    python3 analysis/a2_probes.py
"""
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import RUNS, LABEL, pool_with_z, seeds, style, save, write_table, bars_by_run, legend_top, welch, mean_sd, fmt_p

ALPHAS = np.logspace(-2, 4, 13)


def targets(pool):
    pf, pn = pool["phys_fut"], pool["phys_now"]
    new = {"clearance L +1s": pf[:, 0], "clearance F +1s": pf[:, 1], "clearance R +1s": pf[:, 2],
           "roughness L +1s": pf[:, 3], "roughness C +1s": pf[:, 4], "roughness R +1s": pf[:, 5],
           "tilt now": pool["tilt_now"], "tilt +1s": pool["tilt_fut"]}
    seen = {"clearance L": pn[:, 0], "clearance F": pn[:, 1], "clearance R": pn[:, 2],
            "roughness L": pn[:, 3], "roughness C": pn[:, 4], "roughness R": pn[:, 5]}
    return new, seen


def r2_oof(z, y, groups):
    ok = np.isfinite(y)
    z, y, g = z[ok], y[ok], groups[ok]
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(z, y, g):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(z[tr], y[tr])
        pred[te] = m.predict(z[te])
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    files, pool = pool_with_z()
    new, seen = targets(pool)
    res = {}
    for name, y in {**new, **seen}.items():
        res[name] = {run: [r2_oof(pool["z"][(run, s)], y, pool["group"]) for s in seeds(files, run)] for run in RUNS}
        print(f"[a2] {name:18s}", {r: np.round(v, 3).tolist() for r, v in res[name].items()}, flush=True)

    rows = []
    for name in list(new) + list(seen):
        a, b = res[name]["ppo"], res[name]["ppo_aux"]
        p, d = welch(a, b)
        rows.append({"target": name, "seen by aux loss": "yes" if name in seen else "no",
                     LABEL["ppo"]: "%.3f ± %.3f" % mean_sd(a), LABEL["ppo_aux"]: "%.3f ± %.3f" % mean_sd(b),
                     "gain": f"{np.mean(b) - np.mean(a):+.3f}", "Welch p": fmt_p(p), "Cohen d": f"{d:.2f}"})
    write_table("table_a2_probes", rows)

    plt = style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.0), gridspec_kw=dict(width_ratios=[8, 3.4]))
    short = lambda n: n.replace("clearance ", "clr ").replace("roughness ", "rough ").replace(" +1s", "\n+1 s")
    bars_by_run(a1, [short(n) for n in new], {r: [res[n][r] for n in new] for r in RUNS},
                "probe R² (out of fold)", "a  targets the aux loss never saw")
    bars_by_run(a2, [short(n) for n in seen], {r: [res[n][r] for n in seen] for r in RUNS},
                "", "b  trained targets (sanity)")
    lo = min(0.0, min(min(min(v) for v in res[n].values()) for n in res))
    for ax in (a1, a2):
        ax.set_ylim(lo, 1)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    legend_top(fig)
    save(fig, "fig_a2_probes")


if __name__ == "__main__":
    main()
