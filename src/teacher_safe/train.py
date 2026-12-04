#!/usr/bin/env python3
"""PPO Teacher, plain or with physical auxiliary losses (clearance + terrain roughness).

    python3 train.py --run ppo     --seed 0      # plain PPO
    python3 train.py --run ppo_aux --seed 0      # PPO + aux head z -> future clearance / roughness

The aux head predicts, from z, the WORST clearance (left/front/right) and roughness
(left/centre/right) over the next second (physics.HORIZON steps). Current values are an easy
function of the input; predicting the next second forces z to model motion toward risk.

Saves only the best checkpoint (overwritten when validation success improves):
    models/best_<run>_s<seed>.zip       the PPO model
    models/best_<run>_s<seed>_head.pt   the aux head + rough_max values (ppo_aux only, used by the shields)
"""
import os, argparse
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
import numpy as np, torch, torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from physics import now, future, NAMES, CENTRE

RUNS = ("ppo", "ppo_aux")
STEPS, EVAL_EVERY = 200_000, 5                 # validate every 5 rollouts (~10k steps)
AUX_W, AUX_LR, AUX_STEPS, AUX_BATCH = 1.0, 1e-4, 32, 64
N_VAL, VAL_GOAL_SEED, VAL_RESET_SEED = 40, 1001, 30_000
ROUGH_PCT = 95                                 # rough_max = this percentile of training roughness
# Reproducibility on the Python side: CPU, one thread, deterministic kernels.
DEVICE = os.getenv("PHY_DEVICE", "cpu")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)
HERE = os.path.dirname(os.path.abspath(__file__))


class AuxHead(nn.Module):
    """z (64) -> 6 future targets in metres (physics.NAMES). `mean`, `scale` from the first rollout."""
    def __init__(self, z_dim=64, n=len(NAMES)):
        super().__init__()
        self.lin = nn.Linear(z_dim, n)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, z):
        return self.lin(z) * self.scale + self.mean


def goals(env, n, seed, name):
    """Fixed goal set, created once and shared by every run."""
    path = os.path.join(HERE, "models", name)
    if not os.path.exists(path):
        core = env.unwrapped.core
        state = core.rng.get_state()  # keep the env RNG untouched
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


class Callback(BaseCallback):
    def __init__(self, aux, name, seed):
        super().__init__()
        self.aux, self.name, self.best, self.rollouts = aux, name, -1.0, 0
        self.rng = np.random.RandomState(seed)   # own RNG for aux minibatches
        self.rough_future, self.rough_now = [], []   # centre roughness, for the shields' rough_max

    def _on_training_start(self):
        self.env = self.training_env.envs[0]
        self.val = goals(self.env, N_VAL, VAL_GOAL_SEED, "val_goals_40.npy")
        if self.aux:
            self.head = AuxHead().to(DEVICE)
            params = list(self.model.policy.features_extractor.parameters()) + list(self.head.parameters())
            self.opt = torch.optim.Adam(params, lr=AUX_LR)

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.aux:
            self._aux_step()
        self.rollouts += 1
        if self.rollouts % EVAL_EVERY == 0:
            self._validate()

    def _aux_step(self):
        """A few Adam steps on MSE(head(z), physical targets) over the rollout just collected."""
        buf, enc = self.model.rollout_buffer, self.model.policy.features_extractor
        obs = {k: torch.as_tensor(v[:, 0], device=DEVICE) for k, v in buf.observations.items()}
        y_now = now(obs).cpu().numpy()                         # (N, 6) metres, this step
        yn = future(y_now, buf.episode_starts[:, 0])           # (N, 6) worst over the next second
        self.rough_now += [v for v in y_now[:, CENTRE] if np.isfinite(v)]
        self.rough_future += [v for v in yn[:, CENTRE] if np.isfinite(v)]
        y = torch.as_tensor(yn, dtype=torch.float32, device=DEVICE)
        if self.rollouts == 0:                                 # fix the target mean / SD once
            self.head.mean.copy_(torch.as_tensor(np.nanmean(yn, 0)))
            self.head.scale.copy_(torch.as_tensor(np.maximum(np.nanstd(yn, 0), 0.01)))
            print("[aux targets]", NAMES, "\n  mean", self.head.mean.cpu().numpy().round(3),
                  "\n  SD  ", self.head.scale.cpu().numpy().round(3), flush=True)
        losses = []
        for _ in range(AUX_STEPS):
            i = torch.as_tensor(self.rng.randint(len(y), size=AUX_BATCH), device=DEVICE)
            err = (self.head(enc({k: v[i] for k, v in obs.items()})) - y[i]) / self.head.scale
            ok = torch.isfinite(err)                           # roughness may be NaN (sky / wall only)
            loss = AUX_W * (err[ok] ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            losses.append(loss.item())
        self.logger.record("aux/loss", float(np.mean(losses)))

    def _validate(self):
        score = success_rate(self.model, self.env, self.val, VAL_RESET_SEED)
        self.logger.record("val/success", score)
        print(f"[val] {self.num_timesteps}: {score:.3f} (best {max(score, self.best):.3f})", flush=True)
        if score > self.best:                                  # overwrite: only the best is kept
            self.best = score
            path = os.path.join(HERE, "models", f"best_{self.name}")
            self.model.save(path + ".zip")
            if self.aux:
                torch.save({"head": self.head.state_dict(),
                            "rough_max": float(np.percentile(self.rough_future, ROUGH_PCT)),
                            "rough_max_raw": float(np.percentile(self.rough_now, ROUGH_PCT))}, path + "_head.pt")
        self.model._last_obs = self.training_env.reset()       # validation moved the robot
        self.model._last_episode_starts = np.ones(1, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=RUNS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    name = f"{a.run}_s{a.seed}"
    env = DummyVecEnv([lambda: Monitor(RosNavEnv(use_corruption=False))])
    model = PPO("MultiInputPolicy", env, seed=a.seed, device=DEVICE, verbose=0,
                learning_rate=3e-4, tensorboard_log=os.path.join(HERE, "tb"),
                policy_kwargs=dict(features_extractor_class=MultiModalExtractor,
                                   features_extractor_kwargs=dict(features_dim=64),
                                   net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128])))
    cb = Callback(a.run == "ppo_aux", name, a.seed)
    model.learn(a.steps, callback=cb, tb_log_name=name)
    env.close()
    open(os.path.join(HERE, "models", f"best_{name}.done"), "w").write(f"best_val_success {cb.best}\n")
    print(f"[done] {name}: best validation success {cb.best:.3f}")


if __name__ == "__main__":
    main()
