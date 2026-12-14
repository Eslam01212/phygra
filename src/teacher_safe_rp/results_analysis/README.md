# Results analysis: PPO vs PPO + physical aux over maps 1-4

Paper tables and figures from `results/episodes_map<N>.csv` (or `.xlsx`) written by `test.py`.
Only the runs `ppo` and `ppo_aux` are used. Files without a map number (`episodes.csv`, the old 3-seed run) are skipped.

    cd src/teacher_safe_rp
    pip install pandas scipy matplotlib statsmodels openpyxl
    python3 results_analysis/make_results.py                 # every map in results/
    python3 results_analysis/make_results.py --maps 1 2 3 4  # chosen maps

Outputs go to `results_analysis/out/`: tables as CSV + Markdown + LaTeX, figures as PNG (300 dpi) + PDF.

| file | content |
|---|---|
| table1_main_results | success [Wilson CI], collision, tilt, timeout, steps per map and pooled |
| table2_paired_success | Δ success with goal-bootstrap CI, discordant pairs, paired OR, Cohen h, McNemar + Holm |
| table3_per_seed_success | seed × map success, mean ± SD, seeds won, seed-level Welch / Mann-Whitney |
| table4_failure_modes | Δ collision (clearance) and Δ tilt (roughness), timeout, share of failures |
| table5_pooled_model | logistic GEE over all maps (clustered by goal): one odds ratio per outcome + method × map test |
| table6_steps_paired | steps on pairs both methods solved, Wilcoxon |
| table7_agreement | both / only aux / only PPO / both fail; goals aux better / worse / tie |
| fig1_success_per_map | bars + Wilson CI + seed dots |
| fig2_outcome_breakdown | stacked outcome bars |
| fig3_forest_effects | Δ success / collision / tilt per map and pooled |
| fig4_seed_slopes | per-seed lines PPO → PPO+aux |
| fig5_goal_heatmap | goal × map, aux − PPO success |
| fig6_steps_ecdf | steps-to-goal ECDF |
| fig7_safety_vs_success | collision + tilt vs success per seed |
| fig8_outcome_deltas | Δ of all four outcomes per map |

Method notes are in the docstring of `make_results.py`.
