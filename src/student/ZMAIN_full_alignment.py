
#!/usr/bin/env python3
import argparse
import subprocess
import sys

PY = sys.executable

print("\n===== PROFILE 1 =====", flush=True)
subprocess.run([PY, "make_phygra_dataset.py", "--mode", "1"], check=True)
subprocess.run([PY, "train_phygra.py", "--mode", "1"], check=True)
subprocess.run([PY, "ppo_phygra_zeroshot.py", "--mode", "1"], check=True)
subprocess.run([PY, "probe_phygra.py", "--mode", "1"], check=True)

print("\n===== PROFILE 2 =====", flush=True)
#subprocess.run([PY, "make_phygra_dataset.py", "--mode", "2"], check=True)
subprocess.run([PY, "train_phygra.py", "--mode", "2"], check=True)
subprocess.run([PY, "ppo_phygra_zeroshot.py", "--mode", "2"], check=True)
subprocess.run([PY, "probe_phygra.py", "--mode", "2"], check=True)

print("\n===== PROFILE 3 =====", flush=True)
#subprocess.run([PY, "make_phygra_dataset.py", "--mode", "3"], check=True)
subprocess.run([PY, "train_phygra.py", "--mode", "3"], check=True)
subprocess.run([PY, "ppo_phygra_zeroshot.py", "--mode", "3"], check=True)
subprocess.run([PY, "probe_phygra.py", "--mode", "3"], check=True)

print("\n===== eval_mot =====", flush=True)
subprocess.run([PY, "eval_mot.py", "--mode", args.mode], check=True)

print("\n✅ FULL PHyGRA STUDENT PIPELINE DONE")
