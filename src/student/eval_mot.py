#!/usr/bin/env python3
"""Evaluate local PPO baseline vs profile-matched PHyGRA zero-shot models."""
import os
import argparse
from pathlib import Path
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import env_core
from env_teacher import RosNavEnv
from corruption_profiles import sample_profile

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "ppo_baseline.zip"
TAG = os.getenv("PHYGRA_TAG", "all")


def student_path(profile):
    run = ROOT / "phygra_runs" / f"profile{profile}"
    exp = run if TAG == "all" else run / "ablations" / TAG
    return exp / "models" / f"student_zeroshot_profile{profile}.zip"
N_EP = 100
SEED = 123
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fixed_goals():
    env = RosNavEnv(use_corruption=False)
    try:
        env.core.rng.seed(SEED)
        return np.array([env.core.sample_goal() for _ in range(N_EP)], dtype=np.float32)
    finally:
        env.close()


def evaluate(model_path, profile, goals):
    # env_core imported sample_aug directly, so override its local binding.
    env_core.sample_aug = lambda rng: sample_profile(rng, profile)
    env = Monitor(RosNavEnv(use_corruption=True))
    try:
        model = PPO.load(str(model_path), env=env, device=DEVICE)
        successes = 0
        for ep, goal in enumerate(goals):
            obs, _ = env.reset(seed=SEED + ep, options={"goal": goal})
            done = truncated = success = False
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, truncated, info = env.step(action)
                success |= bool(info.get("is_success", False))
            successes += int(success)
        return 100 * successes / len(goals)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Fair PPO baseline vs PHyGRA comparison")
    parser.add_argument("--mode", choices=("1", "2", "3", "all"), default="all")
    args = parser.parse_args()
    profiles = (1, 2, 3) if args.mode == "all" else (int(args.mode),)
    if not BASELINE.is_file():
        raise FileNotFoundError(f"Missing local baseline PPO: {BASELINE}")
    for profile in profiles:
        if not student_path(profile).is_file():
            raise FileNotFoundError(f"Missing PHyGRA Profile {profile} model: {student_path(profile)}")

    goals = fixed_goals()  # Identical goals for all profiles and models.
    results = np.zeros((len(profiles), 2), dtype=float)
    for i, profile in enumerate(profiles):
        results[i, 0] = evaluate(BASELINE, profile, goals)
        results[i, 1] = evaluate(student_path(profile), profile, goals)
        print(f"Profile {profile}: Baseline={results[i, 0]:.1f}%, "
              f"PHyGRA={results[i, 1]:.1f}%", flush=True)

    out = ROOT / "phygra_runs" / "comparison"
    if TAG != "all":
        out = out / "ablations" / TAG
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "all" else f"_profile{args.mode}"
    csv_path = out / f"fair_results{suffix}.csv"
    plot_path = out / f"fair_comparison{suffix}.png"
    np.savetxt(csv_path, np.c_[profiles, results], delimiter=",",
               header="Profile,Baseline,PHyGRA", comments="", fmt=["%d", "%.2f", "%.2f"])

    x = np.arange(len(profiles))
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - 0.19, results[:, 0], 0.38, label="Baseline")
    b2 = ax.bar(x + 0.19, results[:, 1], 0.38, label="PHyGRA")
    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, [f"Profile {p}" for p in profiles])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Saved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
