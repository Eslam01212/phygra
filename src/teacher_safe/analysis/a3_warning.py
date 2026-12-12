#!/usr/bin/env python3
"""Analysis 3: does z warn of an imminent failure? (frozen encoders, no training of the models)

On the same shared states for every encoder, a logistic regression z -> "this episode ends in a collision
or a tilt within the next k steps" is scored out of fold (5-fold, split by episode). AUROC = how well z
ranks dangerous states above safe ones (0.5 = chance). Neither model was ever trained on these labels.

Outputs analysis/out/<MAP>/fig_a3_warning.{png,pdf}, table_a3_warning.{csv,md}

    python3 analysis/a3_warning.py
"""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import RUNS, LABEL, COLOR, pool_with_z, seeds, style, save, write_table, bars_by_run, welch, mean_sd, fmt_p

warnings.filterwarnings("ignore", category=FutureWarning)
HORIZONS = (5, 10, 20, 30, 50)       # steps (0.1 s each)
K_MAIN = 10                          # 1 s, used for the collision / tilt split


def oof_scores(z, y, groups):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(z, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
        p[te] = m.fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    return roc_auc_score(y, p), average_precision_score(y, p)


def label(pool, k, types=(1, 2)):
    return (np.isin(pool["fail_type"], types) & (pool["steps_to_end"] <= k)).astype(int)


def main():
    files, pool = pool_with_z()
    g = pool["group"]
    auc = {k: {r: [] for r in RUNS} for k in HORIZONS}
    ap = {k: {r: [] for r in RUNS} for k in HORIZONS}
    split = {t: {r: [] for r in RUNS} for t in ("collision", "tilt")}
    base = {}
    for k in HORIZONS:
        y = label(pool, k)
        base[k] = y.mean()
        for run in RUNS:
            for s in seeds(files, run):
                a, p = oof_scores(pool["z"][(run, s)], y, g)
                auc[k][run].append(a); ap[k][run].append(p)
        print(f"[a3] k={k}: positives {100 * y.mean():.1f}%",
              {r: np.round(auc[k][r], 3).tolist() for r in RUNS}, flush=True)
    for t, types in (("collision", (1,)), ("tilt", (2,))):
        y = label(pool, K_MAIN, types)
        for run in RUNS:
            split[t][run] = [oof_scores(pool["z"][(run, s)], y, g)[0] for s in seeds(files, run)]

    rows = []
    for k in HORIZONS:
        pa, d = welch(auc[k]["ppo"], auc[k]["ppo_aux"])
        rows.append({"failure within": f"{k * 0.1:.1f} s", "positive states (%)": f"{100 * base[k]:.1f}",
                     f"AUROC {LABEL['ppo']}": "%.3f ± %.3f" % mean_sd(auc[k]["ppo"]),
                     f"AUROC {LABEL['ppo_aux']}": "%.3f ± %.3f" % mean_sd(auc[k]["ppo_aux"]),
                     "Welch p": fmt_p(pa), "Cohen d": f"{d:.2f}",
                     f"AP {LABEL['ppo']}": "%.3f ± %.3f" % mean_sd(ap[k]["ppo"]),
                     f"AP {LABEL['ppo_aux']}": "%.3f ± %.3f" % mean_sd(ap[k]["ppo_aux"])})
    for t in split:
        pa, d = welch(split[t]["ppo"], split[t]["ppo_aux"])
        rows.append({"failure within": f"{K_MAIN * 0.1:.1f} s, {t} only", "positive states (%)":
                     f"{100 * label(pool, K_MAIN, (1,) if t == 'collision' else (2,)).mean():.1f}",
                     f"AUROC {LABEL['ppo']}": "%.3f ± %.3f" % mean_sd(split[t]["ppo"]),
                     f"AUROC {LABEL['ppo_aux']}": "%.3f ± %.3f" % mean_sd(split[t]["ppo_aux"]),
                     "Welch p": fmt_p(pa), "Cohen d": f"{d:.2f}", f"AP {LABEL['ppo']}": "", f"AP {LABEL['ppo_aux']}": ""})
    write_table("table_a3_warning", rows)

    plt = style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[3, 2]))
    x = np.array(HORIZONS) * 0.1
    for run in RUNS:
        v = np.array([auc[k][run] for k in HORIZONS])
        m, sd = v.mean(1), v.std(1)
        a1.plot(x, m, color=COLOR[run], marker="o", markersize=3.5, label=LABEL[run])
        a1.fill_between(x, m - sd, m + sd, color=COLOR[run], alpha=0.18, linewidth=0)
    a1.set_xlabel("failure within (s)")
    a1.set_ylabel("AUROC from z")
    a1.set_title("a  early warning of collision or tilt", loc="left")
    a1.legend(frameon=False, loc="best")
    bars_by_run(a2, ["collision", "tilt"], {r: [split[t][r] for t in split] for r in RUNS},
                "AUROC from z", f"b  by failure type ({K_MAIN * 0.1:.0f} s)")
    lo = min(min(min(v) for v in auc[k].values()) for k in HORIZONS)
    lo = min(lo, min(min(v) for t in split for v in split[t].values()))
    for ax in (a1, a2):
        ax.set_ylim(max(0.5, np.floor(lo * 20) / 20 - 0.05), 1.0)
    fig.tight_layout()
    save(fig, "fig_a3_warning")


if __name__ == "__main__":
    main()
