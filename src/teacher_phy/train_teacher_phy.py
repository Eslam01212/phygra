#!/usr/bin/env python3
"""PPO Teacher on clean observations, with an optional physical auxiliary loss.

    python3 train_teacher_phy.py --variant all --seed 0

Saves only models/best_<variant>_s<seed>.zip (overwritten when validation improves).
"""
import os, argparse
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from physics_aux import aux_loss, windows, terms, term_scale, DT

# Weights for (motion, clearance, temporal, depth SD). None = plain PPO.
VARIANTS = {"none": None, "all": (1, 1, 1, 1),
            "no_motion": (0, 1, 1, 1), "no_clearance": (1, 0, 1, 1),
            "no_temporal": (1, 1, 0, 1), "no_depth": (1, 1, 1, 0)}
STEPS, EVAL_EVERY = 200_000, 5  # evaluate every 5 rollouts (~10k steps)
AUX_W, AUX_LR, AUX_STEPS, AUX_BATCH = 1.0, 1e-4, 32, 8
N_VAL, VAL_GOAL_SEED, VAL_RESET_SEED = 40, 1001, 30_000
# Reproducibility: CPU + single thread + deterministic kernels (the nets are tiny, CPU is fine).
# Set PHY_DEVICE=cuda to trade exact repeatability for speed.
DEVICE = os.getenv("PHY_DEVICE", "cpu")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
HERE = os.path.dirname(os.path.abspath(__file__))


def goals(env, n, seed, name):
    """Fixed goal set, created once and shared by every variant."""
    path = os.path.join(HERE, "models", name)
    if not os.path.exists(path):
        core = env.unwrapped.core
        state = core.rng.get_state()  # don't disturb the env RNG: first and later runs must match
        core.rng.seed(seed)
        np.save(path, np.array([core.sample_goal() for _ in range(n)], np.float32))
        core.rng.set_state(state)
    return np.load(path)


def success_rate(model, env, goal_set, seed0):
    wins = 0
    for i, g in enumerate(goal_set):
        obs, _ = env.reset(seed=seed0 + i, options={"goal": g})
        done = trunc = False
        while not (done or trunc):
            obs, _, done, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
        wins += int(info["is_success"])
    return wins / len(goal_set)


class PhysicsCallback(BaseCallback):
    def __init__(self, weights, path, seed):
        super().__init__()
        self.w, self.path, self.best, self.rollouts = weights, path, -1.0, 0
        self.rng = np.random.RandomState(seed)  # own RNG for window sampling
        self.scale = None  # per-term size, set from the first rollout (same for all variants of a seed)

    def _pose(self):
        c = self.env.unwrapped.core
        return (c.x, c.y, c.yaw)

    def _on_training_start(self):
        self.env = self.training_env.envs[0]
        self.val = goals(self.env, N_VAL, VAL_GOAL_SEED, "val_goals_40.npy")
        enc = self.model.policy.features_extractor
        self.opt = torch.optim.Adam(enc.parameters(), lr=AUX_LR) if self.w else None

    def _on_rollout_start(self):
        self.poses = [self._pose()]  # pose of obs 0 in this rollout

    def _on_step(self):
        self.poses.append(self._pose())  # pose of the next obs (after auto-reset if done)
        return True

    def _on_rollout_end(self):
        if self.w:
            self._aux()
        self.rollouts += 1
        if self.rollouts % EVAL_EVERY == 0:
            self._validate()

    def _aux(self):
        buf, enc = self.model.rollout_buffer, self.model.policy.features_extractor
        obs = {k: torch.as_tensor(v[:, 0], device=DEVICE) for k, v in buf.observations.items()}
        pose = torch.as_tensor(np.array(self.poses[:len(buf.episode_starts)]), dtype=torch.float32, device=DEVICE)
        ws = windows(buf.episode_starts[:, 0])
        if not ws:
            return

        def window(j):
            i = torch.as_tensor(ws[j], device=DEVICE)
            return ({k: v[i] for k, v in obs.items()}, {k: v[i + 1] for k, v in obs.items()},
                    pose[i], pose[i + 1], i.float() * DT)

        if self.scale is None:
            self.scale = term_scale([terms(*window(j)) for j in range(len(ws))])
            print("[physics term scale] motion, clearance, time, depth =", np.round(self.scale, 4), flush=True)
        losses = []
        for _ in range(AUX_STEPS):
            loss = 0
            for j in self.rng.randint(len(ws), size=AUX_BATCH):
                loss = loss + aux_loss(enc, *window(j), self.w, self.scale)
            loss = AUX_W * loss / AUX_BATCH
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            losses.append(loss.item())
        self.logger.record("aux/physics_loss", float(np.mean(losses)))

    def _validate(self):
        score = success_rate(self.model, self.env, self.val, VAL_RESET_SEED)
        self.logger.record("val/success", score)
        print(f"[val] {self.num_timesteps}: {score:.3f} (best {max(score, self.best):.3f})", flush=True)
        if score > self.best:
            self.best = score
            self.model.save(self.path)  # overwrite: only the best model is kept
        self.model._last_obs = self.training_env.reset()  # validation moved the robot
        self.model._last_episode_starts = np.ones(1, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    name = f"{a.variant}_s{a.seed}"
    env = DummyVecEnv([lambda: Monitor(RosNavEnv(use_corruption=False))])
    model = PPO("MultiInputPolicy", env, seed=a.seed, device=DEVICE, verbose=0,
                learning_rate=3e-4, tensorboard_log=os.path.join(HERE, "tb"),
                policy_kwargs=dict(features_extractor_class=MultiModalExtractor,
                                   features_extractor_kwargs=dict(features_dim=64),
                                   net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128])))
    cb = PhysicsCallback(VARIANTS[a.variant], os.path.join(HERE, "models", f"best_{name}.zip"), a.seed)
    model.learn(a.steps, callback=cb, tb_log_name=name)
    env.close()
    open(os.path.join(HERE, "models", f"best_{name}.done"), "w").write(
        f"best_val_success {cb.best}\nterm_scale {cb.scale}\n")
    print(f"[done] {name}: best validation success {cb.best:.3f}")


if __name__ == "__main__":
    main()
