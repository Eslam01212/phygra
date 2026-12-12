#!/usr/bin/env python3
"""Runs the four analyses for one map (offline, after collect.py).   MAP=map2 python3 analysis/run_all.py"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
for script in ("a1_failures.py", "a2_probes.py", "a3_warning.py", "a4_geometry.py"):
    print(f"\n===== {script}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, cwd=HERE)
