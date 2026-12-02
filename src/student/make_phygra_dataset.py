#!/usr/bin/env python3
"""PHyGRA dataset: independent clean-Teacher and selected-Profile Student Gazebo rollouts.
No ROS bags, paired observations, GAN, KL, or camera calibration.
"""
import os
import argparse
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from corruption_profiles import sample_profile
from env_utils import augment_depth_norm, augment_lidar_norm, augment_prop_norm
from phygra import physics

os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"

TEACHER = "../teacher/models/PPO_teacher.zip"  # Your current Teacher path
parser = argparse.ArgumentParser(description="Generate unpaired PHyGRA data for one profile")
parser.add_argument("--mode", type=int, choices=(1, 2, 3), required=True)
PROFILE = parser.parse_args().mode
OUT = Path(__file__).resolve().parent / "phygra_runs" / f"profile{PROFILE}" / "dataset"
MAX_SAMPLES = int(os.getenv("PHYGRA_SAMPLES", "10000"))
CHUNK = 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ("d0", "l0", "p0", "d1", "l1", "p1", "z0", "z1",
        "tp", "rp", "tt", "rt", "tseg", "rseg")


def corrupt(obs, profile, rng):
    """Apply the selected synthetic corruption, once per sensor frame."""
    return {
        "depth": augment_depth_norm(obs["depth"], profile, rng),
        "lidar": augment_lidar_norm(obs["lidar"], profile, rng),
        "prop": augment_prop_norm(obs["prop"], profile, rng),
    }


@torch.no_grad()
def collect(env, teacher, encoder, rng, count, chunk_id, student):
    """One independent rollout collection; Teacher always controls using CLEAN obs."""
    records, episode = [], 0

    def reset():
        clean, _ = env.reset(seed=int(rng.randint(1, 2**31 - 1)))
        profile = sample_profile(rng, PROFILE) if student else None
        seen = corrupt(clean, profile, rng) if student else clean
        return clean, seen, profile

    def latent(clean):
        x = {k: torch.as_tensor(clean[k], dtype=torch.float32, device=DEVICE)[None]
             for k in ("depth", "lidar", "prop")}
        return encoder(x).squeeze(0).cpu().numpy()

    clean, seen, profile = reset()
    while len(records) < count:
        core = env.core
        pose0 = (core.x, core.y, core.yaw)
        timestamp = core.step_i * core.dt
        action, _ = teacher.predict(clean, deterministic=False)
        nxt, _, done, trunc, _ = env.step(action)
        pose1 = (core.x, core.y, core.yaw)
        seen1 = corrupt(nxt, profile, rng) if student else nxt
        physical = physics(seen, seen1, pose0, pose1, core.dt)
        segment = chunk_id * 10_000 + episode

        if student:
            records.append(dict(d0=seen["depth"], l0=seen["lidar"],
                                p0=seen["prop"], d1=seen1["depth"],
                                l1=seen1["lidar"], p1=seen1["prop"],
                                rp=physical, rt=timestamp, rseg=segment))
        else:
            records.append(dict(z0=latent(clean), z1=latent(nxt),
                                tp=physical, tt=timestamp, tseg=segment))

        clean, seen = nxt, seen1
        if done or trunc:
            episode += 1
            clean, seen, profile = reset()
    return records


def main():
    if MAX_SAMPLES < 1:
        raise ValueError("PHYGRA_SAMPLES must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        for old in OUT.glob(f"{key}_*.npy"):
            old.unlink()  # Avoid mixing this synthetic dataset with old real-bag chunks.

    env = RosNavEnv(use_corruption=False)
    try:
        teacher = PPO.load(TEACHER, env=env, device=DEVICE)
        encoder = next((getattr(teacher.policy, name) for name in (
            "features_extractor", "pi_features_extractor", "vf_features_extractor")
            if isinstance(getattr(teacher.policy, name, None), MultiModalExtractor)), None)
        if encoder is None:
            raise RuntimeError("MultiModalExtractor not found in Teacher PPO")
        encoder.eval()
        teacher.policy.eval()
        rng_t, rng_s = np.random.RandomState(42), np.random.RandomState(314159)
        total, valid_t, valid_s, chunk = 0, 0, 0, 0

        while total < MAX_SAMPLES:
            n = min(CHUNK, MAX_SAMPLES - total)
            # Disjoint Gazebo episodes: row i in Teacher is NOT row i in Student.
            t = collect(env, teacher, encoder, rng_t, n, chunk, student=False)
            s = collect(env, teacher, encoder, rng_s, n, chunk, student=True)
            for key in KEYS:
                rows = s if key in ("d0", "l0", "p0", "d1", "l1", "p1",
                                    "rp", "rt", "rseg") else t
                np.save(OUT / f"{key}_{chunk:05d}.npy",
                        np.asarray([r[key] for r in rows], dtype=np.float32))
            valid_t += sum(np.isfinite(r["tp"][9:11]).all() for r in t)
            valid_s += sum(np.isfinite(r["rp"][9:11]).all() for r in s)
            total += n
            print(f"[chunk {chunk:03d}] {n} unpaired clean/Profile-{PROFILE} transitions; total={total}", flush=True)
            chunk += 1
    finally:
        env.close()

    print(f"[saved] {total} unpaired transitions in {OUT}")
    print(f"[valid depth variability] Teacher={valid_t / total:.1%}, "
          f"Profile-{PROFILE} Student={valid_s / total:.1%}")
    if min(valid_t, valid_s) < .1 * total:
        raise RuntimeError("Depth variability mostly invalid; inspect depth topic and occlusions")


if __name__ == "__main__":
    main()
