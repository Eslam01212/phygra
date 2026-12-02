
#!/usr/bin/env python3
import os, glob, shutil, random, csv, argparse
from pathlib import Path
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter
    except ImportError as e:
        raise ImportError("Install TensorBoard logging: python3 -m pip install tensorboard") from e
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from corruption_profiles import sample_profile

import env_core

TEACHER_PPO = "../teacher/models/PPO_teacher.zip"
parser = argparse.ArgumentParser(description="Select PHyGRA checkpoint and evaluate")
parser.add_argument("--mode", type=int, choices=(1, 2, 3), required=True)
PROFILE = parser.parse_args().mode
TAG = os.getenv("PHYGRA_TAG", "all")
RUN = Path(__file__).resolve().parent / "phygra_runs" / f"profile{PROFILE}"
EXPERIMENT = RUN if TAG == "all" else RUN / "ablations" / TAG
OUT_DIR = str(EXPERIMENT / "models")
STUDENT = str(EXPERIMENT / "models" / "student_fusion.pt")
OUT = f"{OUT_DIR}/student_zeroshot_profile{PROFILE}.zip"
RESULTS = EXPERIMENT / "results"
GOALS_FILE = "./models/fair_eval_goals_50.npy"

SEED = 42
N_EVAL = 50
N_VAL = 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CKPTS = str(EXPERIMENT / "checkpoints" / "student_fusion_ep*.pt")
VAL_GOALS_FILE = "./models/validation_goals_40.npy"  # N_VAL = 40; shared across profiles

os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"



def make_env():
    env_core.sample_aug = lambda rng: sample_profile(rng, PROFILE)
    env = Monitor(RosNavEnv(use_corruption=True))
    env.reset(seed=SEED)
    env.action_space.seed(SEED)
    return env


def replace_with_student(model, path):
    sd = torch.load(
        path, map_location=model.device, weights_only=False
    )["state_dict"]

    seen = set()

    for name in (
        "features_extractor",
        "pi_features_extractor",
        "vf_features_extractor",
    ):
        ext = getattr(model.policy, name, None)

        if isinstance(ext, MultiModalExtractor) and id(ext) not in seen:
            ext.student.load_state_dict(sd, strict=True)
            ext.eval()

            for p in ext.parameters():
                p.requires_grad = False

            seen.add(id(ext))

    if not seen:
        raise RuntimeError("MultiModalExtractor not found in PPO teacher")

    print("[student encoder loaded and frozen]", len(seen))


def get_goals(e, path, count, goal_seed):
    if os.path.exists(path):
        goals = np.load(path)
        if len(goals) != count:
            raise ValueError(
                f"Expected {count} goals in {path}; got {len(goals)}"
            )
        return goals

    c = e.unwrapped.core
    c.rng.seed(goal_seed)

    goals = np.stack([
        c.sample_goal() for _ in range(count)
    ]).astype(np.float32)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, goals)
    return goals


def test_model(model, e, goals, seed_base):
    success = 0

    for i, g in enumerate(goals):
        obs, _ = e.reset(
            seed=seed_base + i,
            options={"goal": g},
        )

        done = trunc = False

        while not (done or trunc):
            action, _ = model.predict(
                obs, deterministic=True
            )
            obs, _, done, trunc, info = e.step(action)

        success += int(info["is_success"])

    return success


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    os.makedirs(OUT_DIR, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(EXPERIMENT / "tensorboard"))
    scores = []

    env = DummyVecEnv([make_env])

    model = PPO.load(
        TEACHER_PPO,
        env=env,
        device=DEVICE,
        print_system_info=False,
    )

    e = env.envs[0]

    val_goals = get_goals(
        e, VAL_GOALS_FILE, N_VAL, 54321
    )

    candidates = sorted(glob.glob(CKPTS))

    if not candidates:
        raise FileNotFoundError(
            f"No Student checkpoints found: {CKPTS}"
        )

    # Use the selected profile for checkpoint selection and final test.
    best_score = -1
    best_path = None

    for path in candidates:
        replace_with_student(model, path)
        score = test_model(model, e, val_goals, 20_000)
        print(f"[Profile {PROFILE} validation] {os.path.basename(path)}: {score}/{N_VAL}")
        epoch = int(Path(path).stem.rsplit("ep", 1)[-1])
        writer.add_scalar("validation/success_pct", 100. * score / N_VAL, epoch)
        scores.append((epoch, Path(path).name, score, N_VAL))
        if score > best_score:
            best_score, best_path = score, path

    # Save the checkpoint selected under this profile.
    shutil.copy2(best_path, STUDENT)

    replace_with_student(model, STUDENT)
    model.save(OUT)

    print(
        f"[selected] {os.path.basename(best_path)}: "
        f"{best_score}/{N_VAL}"
    )

    # Final held-out evaluation under this profile.
    test_goals = get_goals(
        e, GOALS_FILE, N_EVAL, 12345
    )

    success = test_model(
        model, e, test_goals, 10_000
    )

    env.close()
    writer.add_scalar("test/success_pct", 100. * success / N_EVAL, 0)
    writer.close()
    with (RESULTS / "checkpoint_selection.csv").open("w", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(("epoch", "checkpoint", "successes", "total"))
        csv_writer.writerows(scores)
    (RESULTS / "zero_shot_result.txt").write_text(
        f"profile={PROFILE}\nbest_checkpoint={os.path.basename(best_path)}\n"
        f"validation={best_score}/{N_VAL}\ntest={success}/{N_EVAL}\n"
    )

    print(f"[zero-shot TEST Profile {PROFILE}] {success}/{N_EVAL}")
    print(f"[saved] {STUDENT} and {OUT}")


if __name__ == "__main__":
    main()
