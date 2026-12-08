#!/usr/bin/env python3
"""v3: copy plain ppo from ../teacher_safe (never retrained), train ppo_aux for every seed (skips finished
runs), then run the success test on the world that Gazebo has loaded (MAP, default map1).

    python3 ZMAIN.py                                  # seeds 0,1,2, 200k steps each, then test map1
    SEEDS=0 STEPS=100000 N_TEST=20 python3 ZMAIN.py   # quick first pass
    AUX_W=1.0 python3 ZMAIN.py                        # aux loss weight (default 0.5)
"""
import os, glob, shutil, subprocess, sys
from train import HERE

SEEDS = [int(s) for s in os.getenv("SEEDS", "0,1,2").split(",")]
STEPS = os.getenv("STEPS", "200000")
OLD = os.path.join(HERE, "..", "teacher_safe", "models")
NEW = os.path.join(HERE, "models")
os.makedirs(NEW, exist_ok=True)

# Same ppo models and the same validation / test goals as v1 and v2 (fair comparison, no retraining).
for f in glob.glob(os.path.join(OLD, "best_ppo_s*")) + glob.glob(os.path.join(OLD, "*goals*.npy")):
    if not os.path.exists(os.path.join(NEW, os.path.basename(f))):
        shutil.copy2(f, NEW)
        print("[copy]", os.path.basename(f))

for seed in SEEDS:
    if not os.path.exists(os.path.join(NEW, f"best_ppo_s{seed}.done")):
        print(f"[warn] no models/best_ppo_s{seed}.done (looked in {OLD})")
    if os.path.exists(os.path.join(NEW, f"best_ppo_aux_s{seed}.done")):
        continue
    print(f"\n===== ppo_aux seed {seed} =====", flush=True)
    subprocess.run([sys.executable, "train.py", "--run", "ppo_aux", "--seed", str(seed), "--steps", STEPS],
                   cwd=HERE, check=True)

subprocess.run([sys.executable, "test.py"], cwd=HERE, check=True)
print("\nDONE: see results/summary_<MAP>.csv")
