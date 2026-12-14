#!/usr/bin/env python3
"""Paper tables and figures for PPO vs PPO + physical aux, across maps 1-4 (no Gazebo, no training).

Reads   results/episodes_map<N>.(csv|xlsx)  written by test.py (one row per episode).
        Only files with a map number are used (episodes.csv = old 3-seed run, skipped).
        Only runs ppo and ppo_aux are used (shield runs are not part of the paper).
Writes  results_analysis/out/  tables as CSV + Markdown + LaTeX, figures as PNG (300 dpi) + PDF.

    cd src/teacher_safe_rp
    python3 results_analysis/make_results.py                     # every map found in results/
    python3 results_analysis/make_results.py --maps 1 2 3 4      # only these maps
    python3 results_analysis/make_results.py --results results --out results_analysis/out --boot 10000

Statistics (method notes for the paper)
- Pairing: both methods ran the same goals with the same reset seeds, so an episode of ppo and of ppo_aux
  with the same (map, seed, goal) form a pair. Paired tests: exact McNemar; paired odds ratio b/c.
- Confidence intervals of a difference: bootstrap that resamples whole goals (cluster bootstrap), because one
  goal appears once per seed and episodes on the same goal are correlated. Pooled CIs resample goals inside
  each map (stratified). Single-rate CIs: Wilson.
- Multiple maps: Holm correction across the per-map tests of one outcome.
- Pooled model: logistic GEE, outcome ~ method + map, clustered by goal (exchangeable), gives one odds ratio
  over all maps; a second model adds method x map to test whether the effect differs between maps.
- Seeds: ppo seed s and ppo_aux seed s are independent trainings; per-seed tables show the seed spread only.
"""
import os, re, glob, math, argparse
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                   # src/teacher_safe_rp
RUNS = ("ppo", "ppo_aux")
LABEL = {"ppo": "PPO", "ppo_aux": "PPO + physical aux"}
SHORT = {"ppo": "PPO", "ppo_aux": "PPO+aux"}
COLOR = {"ppo": "#f47230", "ppo_aux": "#257de0"}               # same as analysis/common.py
OUTCOMES = ("success", "collision", "tilt", "timeout")
OUTCOME_COLOR = {"success": "#00b894", "collision": "#f2a600", "tilt": "#6a4ce2", "timeout": "#b5b5b5"}
OUTCOME_LINK = {"success": "", "collision": "clearance", "tilt": "roughness", "timeout": ""}
RNG_SEED = 0
OUT = os.path.join(HERE, "out")


# ================================================================ loading
def load(results_dir, maps=None):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "episodes_*"))):
        m = re.fullmatch(r"episodes_map(\d+)\.(csv|xlsx|xls)", os.path.basename(p))
        if not m:
            print("[skip]", p, "(no map number)")
            continue
        n = int(m.group(1))
        if maps and n not in maps:
            continue
        d = pd.read_csv(p) if m.group(2) == "csv" else pd.read_excel(p)
        d = d[d["run"].isin(RUNS)].copy()
        d["map"] = n
        dup = d.duplicated(["run", "seed", "goal"], keep="last")
        if dup.any():
            print(f"[warn] map{n}: {int(dup.sum())} repeated (run, seed, goal) rows, keeping the last of each")
            d = d[~dup]
        rows.append(d)
        print(f"[load] map{n}: {p}  " + ", ".join(
            f"{r} {d[d.run == r].seed.nunique()} seeds x {len(d[d.run == r]) // max(d[d.run == r].seed.nunique(), 1)} goals"
            for r in RUNS))
    if not rows:
        raise SystemExit(f"no episodes_map<N> files in {results_dir}")
    d = pd.concat(rows, ignore_index=True)
    for c in OUTCOMES + ("steps",):
        d[c] = pd.to_numeric(d[c])
    return d


def paired(d):
    """One row per (map, seed, goal) with <outcome>_ppo and <outcome>_ppo_aux columns."""
    w = d.pivot_table(index=["map", "seed", "goal"], columns="run", values=list(OUTCOMES) + ["steps"])
    w.columns = [f"{v}_{r}" for v, r in w.columns]
    w = w.dropna().reset_index()
    lost = len(d) // 2 - len(w)
    if lost > 0:
        print(f"[warn] {lost} episodes have no partner in the other run and are left out of paired stats")
    return w


# ================================================================ statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p, den = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar(a, b):
    """a, b: 0/1 arrays of the same pairs. Returns exact p, n(a=1,b=0), n(a=0,b=1)."""
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p = 1.0 if n10 + n01 == 0 else stats.binomtest(min(n10, n01), n10 + n01).pvalue
    return p, n10, n01


def paired_or(n10, n01):
    """Conditional (paired) odds ratio aux vs ppo with 95% CI (0.5 added if a cell is 0)."""
    a, b = (n10, n01) if n10 and n01 else (n10 + 0.5, n01 + 0.5)
    lo = math.log(a / b)
    se = math.sqrt(1 / a + 1 / b)
    return math.exp(lo), math.exp(lo - 1.96 * se), math.exp(lo + 1.96 * se)


def cohen_h(p1, p2):
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def boot_diff(w, col, maps, B, rng):
    """Cluster bootstrap (resample goals within each map) of mean(col_aux - col_ppo) over the pairs in w.
    Returns {map: draws, 'pooled': draws} (draws of the difference, length B)."""
    out, num_tot, den_tot = {}, 0, 0
    for m in maps:
        g = w[w["map"] == m].groupby("goal")
        diff = (g[f"{col}_ppo_aux"].sum() - g[f"{col}_ppo"].sum()).to_numpy(float)
        cnt = g.size().to_numpy(float)
        idx = rng.integers(0, len(diff), (B, len(diff)))
        num, den = diff[idx].sum(1), cnt[idx].sum(1)
        out[m] = num / den
        num_tot, den_tot = num_tot + num, den_tot + den
    out["pooled"] = num_tot / den_tot
    return out


def ci(draws):
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def fmt_p(p):
    return "n/a" if p is None or not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def pct(x, nd=1):
    return "" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def pct_ci(lo, hi, nd=1, sign=False):
    f = (lambda v: f"{100 * v:+.{nd}f}") if sign else (lambda v: f"{100 * v:.{nd}f}")
    return f"[{f(lo)}, {f(hi)}]"


# ================================================================ output helpers
def out_dir():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def write_table(name, df, caption=""):
    """DataFrame -> CSV + Markdown + LaTeX (booktabs)."""
    d = out_dir()
    df = df.copy()
    df.to_csv(os.path.join(d, name + ".csv"), index=False)
    cols = [str(c) for c in df.columns]
    cells = df.astype(str).values.tolist()
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in cells]
    if caption:
        md = [f"**{name}.** {caption}", ""] + md
    open(os.path.join(d, name + ".md"), "w").write("\n".join(md) + "\n")
    esc = lambda s: (s.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("_", "\\_")
                     .replace("&", "\\&").replace("#", "\\#").replace("<", "$<$").replace(">", "$>$")
                     .replace("±", "$\\pm$").replace("Δ", "$\\Delta$"))
    tex = ["\\begin{table}[t]", "\\centering", "\\small"]
    if caption:
        tex.append(f"\\caption{{{esc(caption)}}}")
    tex += [f"\\label{{tab:{name}}}", "\\begin{tabular}{" + "l" * 2 + "c" * (len(cols) - 2) + "}",
            "\\toprule", " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    prev = None
    for r in cells:
        if prev is not None and r[0] != prev and str(r[0]).lower().startswith("pooled"):
            tex.append("\\midrule")
        tex.append(" & ".join(esc(c) for c in r) + " \\\\")
        prev = r[0]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(d, name + ".tex"), "w").write("\n".join(tex) + "\n")
    print(f"\n[table] {os.path.join(d, name)}.{{csv,md,tex}}")
    print("\n".join(md))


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


def map_names(maps):
    return [f"Map {m}" for m in maps]


# ================================================================ tables
def t1_main(d, w, maps):
    rows = []
    for key in list(maps) + ["pooled"]:
        g = d if key == "pooled" else d[d["map"] == key]
        wp = w if key == "pooled" else w[w["map"] == key]
        p, *_ = mcnemar(wp["success_ppo_aux"].to_numpy(), wp["success_ppo"].to_numpy())
        for r in RUNS:
            e = g[g.run == r]
            k, n = int(e.success.sum()), len(e)
            lo, hi = wilson(k, n)
            seed_sr = e.groupby("seed").success.mean()
            rows.append({
                "Map": "Pooled" if key == "pooled" else f"Map {key}", "Method": SHORT[r],
                "Seeds": e.seed.nunique(), "Episodes": n,
                "Success % [95% CI]": f"{pct(k / n)} {pct_ci(lo, hi)}",
                "Seed SD": pct(seed_sr.std(ddof=1)),
                "Collision %": pct(e.collision.mean()), "Tilt %": pct(e.tilt.mean()),
                "Timeout %": pct(e.timeout.mean()),
                "Steps (success)": f"{e[e.success == 1].steps.mean():.0f}" if k else "",
                "McNemar p (success)": fmt_p(p) if r == "ppo_aux" else ""})
    write_table("table1_main_results", pd.DataFrame(rows),
                "Navigation outcomes per map and pooled over maps (all seeds, same goals and resets for both methods). "
                "Success CI: Wilson. p: exact McNemar on paired episodes, PPO+aux vs PPO.")


def t2_paired(w, maps, boots):
    rows, ps = [], []
    for key in list(maps) + ["pooled"]:
        wp = w if key == "pooled" else w[w["map"] == key]
        a, b = wp["success_ppo_aux"].to_numpy(), wp["success_ppo"].to_numpy()
        p, n10, n01 = mcnemar(a, b)
        orr, olo, ohi = paired_or(n10, n01)
        lo, hi = ci(boots["success"][key])
        rows.append({"Map": "Pooled" if key == "pooled" else f"Map {key}", "Pairs": len(wp),
                     "PPO %": pct(b.mean()), "PPO+aux %": pct(a.mean()),
                     "Δ success pp [95% CI]": f"{100 * (a.mean() - b.mean()):+.1f} {pct_ci(lo, hi, sign=True)}",
                     "Aux-only / PPO-only": f"{n10} / {n01}",
                     "Paired OR [95% CI]": f"{orr:.2f} [{olo:.2f}, {ohi:.2f}]",
                     "Cohen h": f"{cohen_h(a.mean(), b.mean()):+.2f}",
                     "McNemar p": fmt_p(p)})
        ps.append(p)
    adj = holm(ps[:-1]) if len(maps) > 1 else ps[:-1]
    for r, q in zip(rows, list(adj) + [np.nan]):
        r["Holm p"] = fmt_p(q) if np.isfinite(q) else "-"
    write_table("table2_paired_success", pd.DataFrame(rows),
                "Paired success difference, PPO+aux minus PPO. Pairs share map, seed, goal and reset. CI: bootstrap "
                "over goals. Aux-only / PPO-only: discordant pairs. Holm: corrected over maps.")


def t3_seeds(d, maps):
    sr = d.groupby(["run", "seed", "map"]).success.mean().unstack("map")[list(maps)]
    rows = []
    for r in RUNS:
        for s, v in sr.loc[r].iterrows():
            row = {"Method": SHORT[r], "Seed": int(s)}
            row.update({f"Map {m}": pct(v[m]) for m in maps})
            row["Mean over maps"] = pct(v.mean())
            rows.append(row)
        x = sr.loc[r]
        row = {"Method": SHORT[r], "Seed": "mean ± SD"}
        row.update({f"Map {m}": f"{pct(x[m].mean())} ± {pct(x[m].std(ddof=1))}" for m in maps})
        row["Mean over maps"] = f"{pct(x.mean(axis=1).mean())} ± {pct(x.mean(axis=1).std(ddof=1))}"
        rows.append(row)
    common = sorted(set(sr.loc["ppo"].index) & set(sr.loc["ppo_aux"].index))
    diff = sr.loc["ppo_aux"].loc[common] - sr.loc["ppo"].loc[common]
    row = {"Method": "seed index won by aux", "Seed": ""}
    row.update({f"Map {m}": f"{int((diff[m] > 0).sum())}/{len(common)}" for m in maps})
    row["Mean over maps"] = f"{int((diff.values > 0).sum())}/{diff.size}"
    rows.append(row)
    # unpaired seed-level test (seeds are independent trainings): Welch on per-seed success averaged over maps
    a, b = sr.loc["ppo_aux"].mean(axis=1), sr.loc["ppo"].mean(axis=1)
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    row = {"Method": "seed-level test", "Seed": ""}
    row.update({f"Map {m}": fmt_p(stats.ttest_ind(sr.loc['ppo_aux'][m], sr.loc['ppo'][m], equal_var=False).pvalue)
                for m in maps})
    row["Mean over maps"] = f"Welch {fmt_p(t.pvalue)}, MWU {fmt_p(u.pvalue)}"
    rows.append(row)
    write_table("table3_per_seed_success", pd.DataFrame(rows),
                "Success rate (%) of every trained seed on every map. Seed-level test: Welch t-test on per-seed "
                "success (n = seeds per method), the strictest test since each seed is one sample.")


def t4_failures(d, w, maps, boots):
    rows = []
    for o in ("collision", "tilt", "timeout"):
        ps, block = [], []
        for key in list(maps) + ["pooled"]:
            wp = w if key == "pooled" else w[w["map"] == key]
            a, b = wp[f"{o}_ppo_aux"].to_numpy(), wp[f"{o}_ppo"].to_numpy()
            p, n10, n01 = mcnemar(a, b)
            lo, hi = ci(boots[o][key])
            g = d if key == "pooled" else d[d["map"] == key]
            fail = {r: g[(g.run == r) & (g.success == 0)] for r in RUNS}
            block.append({"Outcome": o + (f" ({OUTCOME_LINK[o]})" if OUTCOME_LINK[o] else ""),
                          "Map": "Pooled" if key == "pooled" else f"Map {key}",
                          "PPO %": pct(b.mean()), "PPO+aux %": pct(a.mean()),
                          "Δ pp [95% CI]": f"{100 * (a.mean() - b.mean()):+.1f} {pct_ci(lo, hi, sign=True)}",
                          "Relative change %": f"{100 * (a.mean() - b.mean()) / b.mean():+.0f}" if b.mean() else "",
                          "Share of failures PPO / aux %":
                              f"{pct(fail['ppo'][o].mean(), 0)} / {pct(fail['ppo_aux'][o].mean(), 0)}",
                          "McNemar p": fmt_p(p)})
            ps.append(p)
        adj = holm(ps[:-1]) if len(maps) > 1 else ps[:-1]
        for r, q in zip(block, list(adj) + [np.nan]):
            r["Holm p"] = fmt_p(q) if np.isfinite(q) else "-"
        rows += block
    write_table("table4_failure_modes", pd.DataFrame(rows),
                "Failure modes. Collision relates to the clearance quantity, tilt to the roughness quantity. "
                "Negative Δ = fewer failures with PPO+aux. CI: bootstrap over goals.")


def t5_glmm(d, maps):
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        print("[skip] table5: pip install statsmodels")
        return
    e = d.copy()
    e["aux"] = (e.run == "ppo_aux").astype(int)
    e["cluster"] = e["map"].astype(str) + "_" + e["goal"].astype(str)
    e["map_c"] = e["map"].astype(str)
    e = e.sort_values("cluster")
    rows = []
    for o in OUTCOMES:
        if e[o].sum() < 5:
            continue
        rhs = "aux + C(map_c)" if len(maps) > 1 else "aux"
        fam, cov = sm.families.Binomial(), sm.cov_struct.Exchangeable()
        f1 = smf.gee(f"{o} ~ {rhs}", groups="cluster", data=e, family=fam, cov_struct=cov).fit()
        b, se = f1.params["aux"], f1.bse["aux"]
        het = ""
        if len(maps) > 1:
            f2 = smf.gee(f"{o} ~ aux * C(map_c)", groups="cluster", data=e, family=fam,
                         cov_struct=sm.cov_struct.Exchangeable()).fit()
            names = [n for n in f2.params.index if n.startswith("aux:")]
            het = fmt_p(float(f2.wald_test(" , ".join(f"{n} = 0" for n in names), scalar=True).pvalue))
        rows.append({"Outcome": o + (f" ({OUTCOME_LINK[o]})" if OUTCOME_LINK[o] else ""),
                     "Odds ratio aux vs PPO [95% CI]":
                         f"{math.exp(b):.2f} [{math.exp(b - 1.96 * se):.2f}, {math.exp(b + 1.96 * se):.2f}]",
                     "z": f"{b / se:.2f}", "p": fmt_p(float(f1.pvalues["aux"])),
                     "Method × map p (heterogeneity)": het or "-",
                     "Episodes": len(e), "Goal clusters": e.cluster.nunique()})
    write_table("table5_pooled_model", pd.DataFrame(rows),
                "One model over all maps: logistic GEE, outcome ~ method + map, exchangeable correlation within goal. "
                "Heterogeneity: Wald test of method × map terms (small p = effect differs between maps).")


def t6_steps(w, maps):
    rows = []
    for key in list(maps) + ["pooled"]:
        wp = w if key == "pooled" else w[w["map"] == key]
        both = wp[(wp.success_ppo == 1) & (wp.success_ppo_aux == 1)]
        if len(both) < 2:
            continue
        a, b = both.steps_ppo_aux.to_numpy(), both.steps_ppo.to_numpy()
        p = stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        rows.append({"Map": "Pooled" if key == "pooled" else f"Map {key}", "Pairs both succeed": len(both),
                     "PPO steps median [IQR]": f"{np.median(b):.0f} [{np.percentile(b, 25):.0f}, {np.percentile(b, 75):.0f}]",
                     "PPO+aux steps median [IQR]": f"{np.median(a):.0f} [{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}]",
                     "Median paired diff": f"{np.median(a - b):+.0f}",
                     "Mean ratio aux/PPO": f"{np.mean(a / b):.2f}",
                     "Wilcoxon p": fmt_p(p)})
    write_table("table6_steps_paired", pd.DataFrame(rows),
                "Episode length on pairs that both methods solved (same seed, goal and reset), so goal difficulty "
                "does not bias the comparison. Wilcoxon signed-rank test.")


def t7_agreement(w, maps):
    rows = []
    for key in list(maps) + ["pooled"]:
        wp = w if key == "pooled" else w[w["map"] == key]
        a, b = wp.success_ppo_aux, wp.success_ppo
        n = len(wp)
        cnt = {"Both succeed": ((a == 1) & (b == 1)).sum(), "Only PPO+aux": ((a == 1) & (b == 0)).sum(),
               "Only PPO": ((a == 0) & (b == 1)).sum(), "Both fail": ((a == 0) & (b == 0)).sum()}
        row = {"Map": "Pooled" if key == "pooled" else f"Map {key}", "Pairs": n}
        row.update({k: f"{v} ({pct(v / n, 0)}%)" for k, v in cnt.items()})
        # goal level: goals where aux wins on more seeds than it loses
        g = wp.assign(dd=a - b).groupby(["map", "goal"]).dd.sum()
        row["Goals aux better / worse / tie"] = f"{(g > 0).sum()} / {(g < 0).sum()} / {(g == 0).sum()}"
        rows.append(row)
    write_table("table7_agreement", pd.DataFrame(rows),
                "Paired outcome agreement. Goal level: per goal, sum over seeds of (aux success - PPO success).")


# ================================================================ figures
def per_seed(d, col="success"):
    return d.groupby(["map", "run", "seed"])[col].mean()


def f1_success(d, maps, plt):
    keys = list(maps) + ["pooled"]
    sr = per_seed(d)
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(keys), 2.8))
    x, wd = np.arange(len(keys)), 0.38
    rng = np.random.default_rng(RNG_SEED)
    for i, r in enumerate(RUNS):
        for j, key in enumerate(keys):
            e = d[d.run == r] if key == "pooled" else d[(d.run == r) & (d["map"] == key)]
            k, n = e.success.sum(), len(e)
            lo, hi = wilson(k, n)
            xi = x[j] + (i - 0.5) * wd
            ax.bar(xi, 100 * k / n, wd * 0.92, color=COLOR[r], label=LABEL[r] if j == 0 else None,
                   alpha=0.55 if key == "pooled" else 1.0, edgecolor=COLOR[r], linewidth=1)
            ax.errorbar(xi, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]],
                        color="#191919", capsize=3, lw=1)
            s = (sr.xs(r, level="run").values if key == "pooled"
                 else sr.loc[(key, r)].values)
            ax.scatter(xi + rng.uniform(-wd * 0.2, wd * 0.2, len(s)), 100 * s, s=9, color="white",
                       edgecolor="#191919", linewidth=0.6, zorder=3)
    ax.set_xticks(x, map_names(maps) + ["Pooled"])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "fig1_success_per_map")
    plt.close(fig)


def f2_outcomes(d, maps, plt):
    keys = list(maps) + ["pooled"]
    fig, ax = plt.subplots(figsize=(1.2 + 1.2 * len(keys), 3.0))
    pos, labels = [], []
    for j, key in enumerate(keys):
        for i, r in enumerate(RUNS):
            e = d[d.run == r] if key == "pooled" else d[(d.run == r) & (d["map"] == key)]
            xi = j * 2.6 + i
            bottom = 0
            for o in OUTCOMES:
                v = 100 * e[o].mean()
                ax.bar(xi, v, 0.85, bottom=bottom, color=OUTCOME_COLOR[o], edgecolor="white", linewidth=0.8,
                       label=o.capitalize() if (j == 0 and i == 0) else None)
                if v >= 6:
                    ax.text(xi, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if o != "timeout" else "#191919")
                bottom += v
            pos.append(xi)
            labels.append(SHORT[r])
        ax.text(j * 2.6 + 0.5, -14, "Pooled" if key == "pooled" else f"Map {key}", ha="center", fontsize=9)
    ax.set_xticks(pos, labels, fontsize=7)
    ax.set_ylabel("Episodes (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig2_outcome_breakdown")
    plt.close(fig)


def f3_forest(w, maps, boots, plt):
    keys = list(maps) + ["pooled"]
    outs = ("success", "collision", "tilt")
    fig, axs = plt.subplots(1, len(outs), figsize=(2.3 * len(outs), 0.45 * len(keys) + 1.0), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, o in zip(axs, outs):
        for yi, key in zip(y, keys):
            wp = w if key == "pooled" else w[w["map"] == key]
            dv = wp[f"{o}_ppo_aux"].mean() - wp[f"{o}_ppo"].mean()
            lo, hi = ci(boots[o][key])
            good = (dv > 0) if o == "success" else (dv < 0)
            c = COLOR["ppo_aux"] if good else COLOR["ppo"]
            if wp[f"{o}_ppo_aux"].sum() + wp[f"{o}_ppo"].sum() == 0:   # no events on this map
                ax.text(0, yi, "  no events", va="center", ha="left", fontsize=7, color="#666666")
                continue
            if dv == 0:
                c = "#666666"
            ax.plot([100 * lo, 100 * hi], [yi, yi], color=c, lw=2)
            ax.scatter(100 * dv, yi, s=60 if key == "pooled" else 30, marker="D" if key == "pooled" else "o",
                       color=c, zorder=3)
        ax.axvline(0, color="#666666", lw=1)
        ttl = {"success": "Δ success (pp)", "collision": "Δ collision (pp)\nclearance", "tilt": "Δ tilt (pp)\nroughness"}
        ax.set_title(ttl[o])
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, map_names(maps) + ["Pooled"])
    fig.text(0.5, -0.02, "PPO+aux minus PPO, 95% bootstrap CI over goals (blue = favours aux)", ha="center", fontsize=8)
    save(fig, "fig3_forest_effects")
    plt.close(fig)


def f4_seed_slopes(d, maps, plt):
    sr = per_seed(d)
    fig, axs = plt.subplots(1, len(maps), figsize=(1.8 * len(maps) + 0.4, 2.6), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], maps):
        a, b = sr.loc[(m, "ppo_aux")], sr.loc[(m, "ppo")]
        for s in sorted(set(a.index) & set(b.index)):
            up = a[s] > b[s]
            ax.plot([0, 1], [100 * b[s], 100 * a[s]], color=COLOR["ppo_aux"] if up else COLOR["ppo"],
                    lw=1.2, alpha=0.8, marker="o", ms=3)
        ax.plot([0, 1], [100 * b.mean(), 100 * a.mean()], color="#191919", lw=2.5, marker="s", ms=5)
        ax.set_xticks([0, 1], [SHORT["ppo"], SHORT["ppo_aux"]])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"Map {m}")
        ax.grid(axis="x", visible=False)
    axs[0][0].set_ylabel("Success rate per seed (%)")
    save(fig, "fig4_seed_slopes")
    plt.close(fig)


def f5_goal_heatmap(w, maps, plt):
    g = w.assign(dd=w.success_ppo_aux - w.success_ppo).groupby(["map", "goal"]).dd.mean().unstack("goal")
    g = g.reindex(list(maps))
    fig, ax = plt.subplots(figsize=(min(12, 0.08 * g.shape[1] + 1.5), 0.45 * len(maps) + 0.9))
    im = ax.imshow(g.values, aspect="auto", cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(maps)), map_names(maps))
    ax.set_xlabel("Goal index")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("aux − PPO success\n(mean over seeds)", fontsize=7)
    save(fig, "fig5_goal_heatmap")
    plt.close(fig)


def f6_steps_ecdf(d, maps, plt):
    fig, axs = plt.subplots(1, len(maps), figsize=(1.9 * len(maps) + 0.4, 2.4), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], maps):
        for r in RUNS:
            s = np.sort(d[(d["map"] == m) & (d.run == r) & (d.success == 1)].steps.to_numpy())
            if len(s):
                ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=COLOR[r], label=LABEL[r])
        ax.set_title(f"Map {m}")
        ax.set_xlabel("Steps to goal")
    axs[0][0].set_ylabel("Fraction of successes")
    axs[0][0].legend(frameon=False, loc="lower right")
    save(fig, "fig6_steps_ecdf")
    plt.close(fig)


def f7_safety_vs_success(d, maps, plt):
    sr = d.assign(unsafe=d.collision + d.tilt).groupby(["map", "run", "seed"])[["success", "unsafe"]].mean()
    markers = "osD^vP*X"
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for i, m in enumerate(maps):
        for r in RUNS:
            e = sr.loc[(m, r)]
            ax.scatter(100 * e.unsafe, 100 * e.success, color=COLOR[r], marker=markers[i % len(markers)],
                       s=22, alpha=0.85, edgecolor="white", linewidth=0.4)
            ax.scatter(100 * e.unsafe.mean(), 100 * e.success.mean(), color=COLOR[r],
                       marker=markers[i % len(markers)], s=90, edgecolor="#191919", linewidth=1, zorder=3)
    for r in RUNS:
        ax.scatter([], [], color=COLOR[r], label=LABEL[r])
    for i, m in enumerate(maps):
        ax.scatter([], [], color="#666666", marker=markers[i % len(markers)], label=f"Map {m}")
    ax.set_xlabel("Collision + tilt (%)")
    ax.set_ylabel("Success (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Each seed (small) and mean (large)", fontsize=8)
    save(fig, "fig7_safety_vs_success")
    plt.close(fig)


def f8_per_map_delta_bars(w, maps, boots, plt):
    """Compact figure: Δ for all four outcomes, grouped by map (alternative to the forest plot)."""
    keys = list(maps) + ["pooled"]
    fig, ax = plt.subplots(figsize=(1.4 + 1.2 * len(keys), 2.8))
    wd = 0.2
    for i, o in enumerate(OUTCOMES):
        for j, key in enumerate(keys):
            wp = w if key == "pooled" else w[w["map"] == key]
            dv = 100 * (wp[f"{o}_ppo_aux"].mean() - wp[f"{o}_ppo"].mean())
            lo, hi = ci(boots[o][key])
            xi = j + (i - 1.5) * wd
            ax.bar(xi, dv, wd * 0.9, color=OUTCOME_COLOR[o], label=o.capitalize() if j == 0 else None)
            ax.errorbar(xi, dv, yerr=[[dv - 100 * lo], [100 * hi - dv]], color="#191919", capsize=2, lw=0.8)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xticks(range(len(keys)), map_names(maps) + ["Pooled"])
    ax.set_ylabel("PPO+aux − PPO (pp)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig8_outcome_deltas")
    plt.close(fig)


# ================================================================ main
def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(ROOT, "results"), help="folder with episodes_map<N> files")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--maps", type=int, nargs="*", help="map numbers to use (default: all found)")
    ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples")
    args = ap.parse_args()
    OUT = args.out

    d = load(args.results, set(args.maps) if args.maps else None)
    maps = sorted(d["map"].unique())
    w = paired(d)
    rng = np.random.default_rng(RNG_SEED)
    boots = {o: boot_diff(w, o, maps, args.boot, rng) for o in OUTCOMES}
    print(f"[info] maps {maps}, {len(d)} episodes, {len(w)} pairs, {args.boot} bootstrap resamples")

    t1_main(d, w, maps)
    t2_paired(w, maps, boots)
    t3_seeds(d, maps)
    t4_failures(d, w, maps, boots)
    t5_glmm(d, maps)
    t6_steps(w, maps)
    t7_agreement(w, maps)

    plt = style()
    f1_success(d, maps, plt)
    f2_outcomes(d, maps, plt)
    f3_forest(w, maps, boots, plt)
    f4_seed_slopes(d, maps, plt)
    f5_goal_heatmap(w, maps, plt)
    f6_steps_ecdf(d, maps, plt)
    f7_safety_vs_success(d, maps, plt)
    f8_per_map_delta_bars(w, maps, boots, plt)
    print(f"\n[done] outputs in {OUT}")


if __name__ == "__main__":
    main()
