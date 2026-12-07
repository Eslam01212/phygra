#!/usr/bin/env python3
"""v2: train ppo_aux for every seed (skips finished runs), then run the success test.
Plain ppo is NOT retrained: copy models/best_ppo_s*.zip + .done from ../teacher_safe/models first.

    python3 ZMAIN.py                                  # seeds 0,1,2, 200k steps each
    SEEDS=0 STEPS=100000 N_TEST=20 python3 ZMAIN.py   # quick first pass
    AUX_W=1.0 python3 ZMAIN.py                        # aux loss weight (default 0.5)
"""
import os, subprocess, sys
from train import HERE

SEEDS = [int(s) for s in os.getenv("SEEDS", "0,1,2").split(",")]
STEPS = os.getenv("STEPS", "200000")
RUNS = os.getenv("RUNS", "ppo_aux").split(",")

for seed in SEEDS:
    if not os.path.exists(os.path.join(HERE, "models", f"best_ppo_s{seed}.done")):
        print(f"[warn] no models/best_ppo_s{seed}.done: copy it from ../teacher_safe/models (ppo is not retrained)")
    for run in RUNS:
        if os.path.exists(os.path.join(HERE, "models", f"best_{run}_s{seed}.done")):
            continue
        print(f"\n===== {run} seed {seed} =====", flush=True)
        subprocess.run([sys.executable, "train.py", "--run", run, "--seed", str(seed), "--steps", STEPS],
                       cwd=HERE, check=True)

subprocess.run([sys.executable, "test.py"], cwd=HERE, check=True)
print("\nDONE: see results/summary_<MAP>.csv")
