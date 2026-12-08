#!/usr/bin/env python3
"""Train ppo and ppo_aux for every seed (skips finished runs), then run the success test.

    python3 ZMAIN.py                                  # seeds 0,1,2, 200k steps each
    SEEDS=0 STEPS=100000 N_TEST=20 python3 ZMAIN.py   # quick first pass
"""
import os, subprocess, sys
from train import RUNS, HERE

SEEDS = [int(s) for s in os.getenv("SEEDS", "0,1,2").split(",")]
STEPS = os.getenv("STEPS", "200000")

for seed in SEEDS:
    for run in RUNS:
        if os.path.exists(os.path.join(HERE, "models", f"best_{run}_s{seed}.done")):
            continue
        print(f"\n===== {run} seed {seed} =====", flush=True)
        subprocess.run([sys.executable, "train.py", "--run", run, "--seed", str(seed), "--steps", STEPS],
                       cwd=HERE, check=True)

subprocess.run([sys.executable, "test.py"], cwd=HERE, check=True)
print("\nDONE: see results/summary_<MAP>.csv")
