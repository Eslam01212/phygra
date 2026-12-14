# Analysis: why the physical aux loss helps (ppo vs ppo_aux)

No training. Everything uses the frozen `models/best_ppo_s*.zip` and `models/best_ppo_aux_s*.zip` (5 seeds each).
The shield runs are not part of this analysis.

| # | question | script | needs | figure / table |
|---|---|---|---|---|
| 1 | How do the two models fail, and do they drive differently near danger? | `a1_failures.py` | part A: `results/episodes_map*.csv` (already there); part B: logs | `fig_a1_outcomes`, `fig_a1_behaviour`, `table_a1_outcomes`, `table_a1_paired`, `table_a1_behaviour` |
| 2 | Can physics the aux loss never saw (1 s ahead, body tilt) be read linearly from z? | `a2_probes.py` | logs | `fig_a2_probes`, `table_a2_probes` |
| 3 | Does z warn of a collision or tilt before it happens? | `a3_warning.py` | logs | `fig_a3_warning`, `table_a3_warning` |
| 4 | Do distances in z follow physical distances, and do seeds agree? | `a4_geometry.py` | logs | `fig_a4_geometry`, `fig_a4_tsne`, `table_a4_geometry` |

Outputs go to `analysis/out/<MAP>/` as PNG + PDF (figures) and CSV + Markdown (tables).

## Run

    # 1. Logging pass, Gazebo up with the same world as test.py (about one test.py run long)
    cd src/teacher_safe_rp
    python3 analysis/collect.py                    # map1 -> analysis/logs/map1/<run>_s<seed>.npz
    MAP=map2 python3 analysis/collect.py           # map2 (Gazebo running map2)

    # 2. Analyses, offline (no Gazebo); CPU minutes
    pip install scikit-learn scipy matplotlib     # if missing
    python3 analysis/run_all.py                    # all four, map1
    MAP=map2 python3 analysis/run_all.py

`collect.py` replays the 100 test goals with the same reset seeds as `test.py` and prints, per model, how many
episode outcomes match `results/episodes_<MAP>.csv`. If they do not all match, the simulator was not
deterministic for that run; the analyses are still valid (they use the logged episodes), but say so in the paper.
If you re-run `collect.py`, delete `analysis/out/<MAP>/pool_cache.npz`.

## Method notes (for the paper)

- **Shared states.** Analyses 2-4 probe every encoder on the same states: an equal random sample of the saved
  observations from all 10 logs (both models, all seeds). This removes the confound that each policy visits
  different states. Behaviour (analysis 1B) uses each model's own episodes, since that is what it measures.
- **Out-of-fold scores.** Probes are 5-fold cross-validated with folds split by episode, so no episode is in
  both train and test. Ridge (alpha by inner CV) for regression, logistic regression (balanced) for warning.
- **Seen vs unseen targets.** The aux loss trained z on the *current* clearance L/F/R and roughness L/C/R.
  PPO+aux winning on those is expected and is shown only as a sanity check. The claim rests on targets it
  never saw: the worst value over the next 1 s, body tilt now and over the next 1 s, and imminent failure.
- **Statistics.** Each number is mean ± SD over 5 seeds; Welch t-test p and Cohen's d over seeds. With 5 seeds
  the tests have low power, so report effect sizes too. Outcome rates use Wilson 95% CIs and paired exact
  McNemar tests on the same (seed, goal) pairs. CKA pairs between seeds are not independent, so read that p
  as descriptive.
- **Danger thresholds.** Obstacle close = front clearance < 0.6 m (collision at 0.3 m). Rough ground = centre
  roughness above the 90th percentile of all logged steps. Both are set in `a1_failures.py`.
