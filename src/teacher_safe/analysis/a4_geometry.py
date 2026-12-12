#!/usr/bin/env python3
"""Analysis 4: geometry of z (frozen encoders, same shared states for every encoder).

    RSA      Spearman correlation between pairwise distances in z and pairwise distances in physical state.
             Two physical spaces: "future" (clearance L/F/R + roughness L/C/R over the next 1 s + tilt over the
             next 1 s; never seen by the aux loss) and "current" (the 6 quantities now; seen by the aux loss).
    kNN      overlap (Jaccard) between each state's 10 nearest neighbours in z and in future physical state.
    CKA      linear CKA between every pair of encoders: do different seeds learn the same representation?
    t-SNE    2-D map of z for one seed per model (the median-RSA seed), coloured by front clearance / roughness.

Outputs analysis/out/<MAP>/fig_a4_geometry.{png,pdf}, fig_a4_tsne.{png,pdf}, table_a4_geometry.{csv,md}

    python3 analysis/a4_geometry.py
"""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from common import (RUNS, LABEL, COLOR, SEED_POOL, pool_with_z, seeds, style, save, write_table,
                    bars_by_run, legend_top, welch, mean_sd, fmt_p)

N_RSA, N_KNN, N_CKA, N_TSNE, K = 1500, 3000, 5000, 2500, 10


def zscore(x):
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)


def rsa(z, phys):
    return spearmanr(pdist(z), pdist(zscore(phys))).statistic


def knn_overlap(z, phys, k=K):
    a = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(zscore(phys)).kneighbors(zscore(phys), return_distance=False)[:, 1:]
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)]))


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float(np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def main():
    files, pool = pool_with_z()
    rng = np.random.RandomState(SEED_POOL)
    fut = np.column_stack([pool["phys_fut"], pool["tilt_fut"]])
    cur = pool["phys_now"]
    ok = np.where(np.isfinite(fut).all(1) & np.isfinite(cur).all(1))[0]
    i_rsa = rng.choice(ok, min(N_RSA, len(ok)), replace=False)
    i_knn = rng.choice(ok, min(N_KNN, len(ok)), replace=False)
    i_cka = rng.choice(len(cur), min(N_CKA, len(cur)), replace=False)
    keys = [(r, s) for r in RUNS for s in seeds(files, r)]

    res = {m: {r: [] for r in RUNS} for m in ("rsa_future", "rsa_current", "knn")}
    for (r, s) in keys:
        z = pool["z"][(r, s)]
        res["rsa_future"][r].append(rsa(z[i_rsa], fut[i_rsa]))
        res["rsa_current"][r].append(rsa(z[i_rsa], cur[i_rsa]))
        res["knn"][r].append(knn_overlap(z[i_knn], fut[i_knn]))
        print(f"[a4] {r} s{s}: RSA future {res['rsa_future'][r][-1]:.3f}  current {res['rsa_current'][r][-1]:.3f}"
              f"  kNN {res['knn'][r][-1]:.3f}", flush=True)
    C = np.array([[cka(pool["z"][a][i_cka], pool["z"][b][i_cka]) for b in keys] for a in keys])
    n = len(keys)
    cka_within = {r: [C[i, j] for i in range(n) for j in range(i + 1, n) if keys[i][0] == keys[j][0] == r] for r in RUNS}
    cka_across = [C[i, j] for i in range(n) for j in range(n) if keys[i][0] == "ppo" and keys[j][0] == "ppo_aux"]

    names = {"rsa_future": "RSA with future physical state (unseen)", "rsa_current": "RSA with current quantities (seen)",
             "knn": f"{K}-NN overlap with future physical state"}
    rows = []
    for m, name in names.items():
        a, b = res[m]["ppo"], res[m]["ppo_aux"]
        p, d = welch(a, b)
        rows.append({"measure": name, LABEL["ppo"]: "%.3f ± %.3f" % mean_sd(a),
                     LABEL["ppo_aux"]: "%.3f ± %.3f" % mean_sd(b), "Welch p": fmt_p(p), "Cohen d": f"{d:.2f}"})
    p, d = welch(cka_within["ppo"], cka_within["ppo_aux"])
    rows.append({"measure": "CKA between seeds of the same model", LABEL["ppo"]: "%.3f ± %.3f" % mean_sd(cka_within["ppo"]),
                 LABEL["ppo_aux"]: "%.3f ± %.3f" % mean_sd(cka_within["ppo_aux"]), "Welch p": fmt_p(p) + " (pairs not independent)",
                 "Cohen d": f"{d:.2f}"})
    rows.append({"measure": "CKA PPO vs PPO+aux seeds", LABEL["ppo"]: "%.3f ± %.3f" % mean_sd(cka_across),
                 LABEL["ppo_aux"]: "", "Welch p": "", "Cohen d": ""})
    write_table("table_a4_geometry", rows)

    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[2.2, 1.4, 2.4]))
    bars_by_run(axes[0], ["RSA\nfuture (unseen)", "RSA\ncurrent (seen)", f"{K}-NN\noverlap"],
                {r: [res[m][r] for m in names] for r in RUNS}, "score", "a  z distances follow physics")
    bars_by_run(axes[1], ["within\nseeds"], {r: [cka_within[r]] for r in RUNS}, "linear CKA",
                "b  seed agreement")
    axes[1].set_ylim(0, 1)
    im = axes[2].imshow(C, vmin=min(0.5, C.min()), vmax=1, cmap="Blues")
    tick = [f"{'aux' if r == 'ppo_aux' else 'ppo'} s{s}" for r, s in keys]
    axes[2].set_xticks(range(len(keys)), tick, rotation=90, fontsize=6)
    axes[2].set_yticks(range(len(keys)), tick, fontsize=6)
    axes[2].grid(False)
    n0 = len(seeds(files, "ppo"))
    for v in (n0 - 0.5,):
        axes[2].axhline(v, color="white", linewidth=2); axes[2].axvline(v, color="white", linewidth=2)
    axes[2].set_title("c  linear CKA between encoders", loc="left")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    legend_top(fig)
    save(fig, "fig_a4_geometry")

    # t-SNE of the median-RSA seed of each model, same states for both
    i_t = rng.choice(ok, min(N_TSNE, len(ok)), replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.0))
    colour = ((pool["phys_now"][i_t, 1], "front clearance (m)", "viridis"),
              (pool["phys_now"][i_t, 4], "centre roughness (m)", "magma"))
    for col, run in enumerate(RUNS):
        ss = seeds(files, run)
        s = ss[int(np.argsort(res["rsa_future"][run])[len(ss) // 2])]
        emb = TSNE(2, perplexity=40, init="pca", random_state=SEED_POOL).fit_transform(zscore(pool["z"][(run, s)][i_t]))
        for row, (c, name, cmap) in enumerate(colour):
            ax = axes[row, col]
            sc = ax.scatter(emb[:, 0], emb[:, 1], c=c, s=3, cmap=cmap, linewidths=0,
                            vmin=np.nanpercentile(c, 2), vmax=np.nanpercentile(c, 98))
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(f"{LABEL[run]} (seed {s})", color=COLOR[run])
            if col == 1:
                fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label=name)
    fig.tight_layout()
    save(fig, "fig_a4_tsne")


if __name__ == "__main__":
    main()
