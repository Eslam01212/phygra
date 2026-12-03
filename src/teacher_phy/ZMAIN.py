#!/usr/bin/env python3
"""Train every variant x seed (skips finished runs), then run the fair test.

    python3 ZMAIN.py                                  # 6 variants x 3 seeds, 200k steps each
    SEEDS=0 STEPS=20000 N_TEST=20 python3 ZMAIN.py    # quick first pass
N_TEST and ARMS are passed on to test_teacher_phy.py.
"""
import os, subprocess, sys
from train_teacher_phy import VARIANTS, HERE

SEEDS = [int(s) for s in os.getenv("SEEDS", "0,1,2").split(",")]
STEPS = os.getenv("STEPS", "200000")

for seed in SEEDS:  # seed-major: a complete comparison exists after each seed
    for variant in VARIANTS:
        if os.path.exists(os.path.join(HERE, "models", f"best_{variant}_s{seed}.done")):
            continue
        print(f"\n===== {variant} seed {seed} =====", flush=True)
        subprocess.run([sys.executable, "train_teacher_phy.py", "--variant", variant,
                        "--seed", str(seed), "--steps", STEPS], cwd=HERE, check=True)

subprocess.run([sys.executable, "test_teacher_phy.py"], cwd=HERE, check=True)
print("\nDONE: see results/summary.csv")
