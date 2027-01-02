#!/usr/bin/env python3
"""v3 PPO Teacher, plain or with physical auxiliary losses (clearance, terrain roughness, privileged tilt).

    python3 train.py --run ppo_aux --seed 0      # PPO + joint aux loss + quantile risk head
    python3 train.py --run ppo     --seed 0      # plain PPO (same as teacher_safe: copy those models instead)

Two linear heads on z:
  aux head   (inside the policy, aux.AuxPolicy) z -> 15 targets (aux.AUX_NAMES): current clearance /
             roughness, IMU tilt after the action, and the worst of all of them over the NEXT second.
             AUX_MODE=sep (default, as v1): 32 extra Adam steps on encoder + aux head after each rollout.
             AUX_MODE=joint (as v2): its loss is added to the PPO loss on every PPO minibatch.
  risk head  z.detach() -> worst clearance / roughness / tilt over the next second (physics.HORIZON),
             trained after each rollout with a quantile loss (aux.TAU). Never touches the encoder. Shield only.
Labels that need the IMU or the future are built once per rollout from the rollout buffer (_risk_step) and
looked up by buffer row inside the PPO minibatch (the buffer hook in _on_training_start).

Saves only the best checkpoint (overwritten when validation success improves):
    models/best_<run>_s<seed>.zip       the PPO model
    models/best_<run>_s<seed>_head.pt   risk head ('head'), aux head, rough_max values (ppo_aux only)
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
from physics import now, future, CENTRE
import aux as A
from aux import AuxPolicy, RiskHead, pinball, mse, AUX_NAMES

RUNS = ("ppo", "ppo_aux")
STEPS, EVAL_EVERY = 200_000, 5                 # validate every 5 rollouts (~10k steps)
# How the aux loss trains the encoder (see README "Why"):
#   sep   (default) v1 scheme: AUX_STEPS extra Adam steps on encoder + aux head after each rollout.
#         Data: v1 ppo_aux crashed clearly less than ppo (map1 38 -> 27%, p=0.003; map2 58 -> 48%, p=0.005).
#   joint v2 scheme: aux loss added to every PPO minibatch. Data: the crash reduction vanished (38 -> 36%, p=0.61).
AUX_MODE = os.getenv("AUX_MODE", "sep")
A.AUX_W = float(os.getenv("AUX_W", 1.0 if AUX_MODE == "sep" else A.AUX_W))
AUX_LR, AUX_STEPS, AUX_BATCH = 1e-4, 32, 64           # sep mode only (same values as v1)
RISK_LR, RISK_STEPS, RISK_BATCH = 1e-3, 64, 128   # risk head only (detached z)
CAL_ROLLOUTS = 10                              # rough_max = percentile of the risk head's own recent predictions
N_VAL, VAL_GOAL_SEED, VAL_RESET_SEED = 40, 1001, 30_000
ROUGH_PCT = 95                                 # rough_max = this percentile of training roughness
# Reproducibility on the Python side: CPU, one thread, deterministic kernels.
DEVICE = os.getenv("PHY_DEVICE", "cpu")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)
HERE = os.path.dirname(os.path.abspath(__file__))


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
        self.rng = np.random.RandomState(seed)   # own RNG for risk-head minibatches
        self.rough_pred, self.rough_now = [], []   # centre roughness: risk-head output (per rollout) / sensors

    def _on_training_start(self):
        self.env = self.training_env.envs[0]
        self.val = goals(self.env, N_VAL, VAL_GOAL_SEED, "val_goals_40.npy")
        if self.aux:
            self.policy = self.model.policy
            self.head = RiskHead().to(DEVICE)
            self.opt = torch.optim.Adam(self.head.parameters(), lr=RISK_LR)
            self.aux_opt = torch.optim.Adam(list(self.policy.features_extractor.parameters())
                                            + list(self.policy.aux_head.parameters()), lr=AUX_LR)
            buf = self.model.rollout_buffer
            self.tilt = np.zeros((buf.buffer_size, 2))         # |roll|, |pitch| after the action of each row
            get = buf._get_samples

            def get_with_rows(batch_inds, *args, **kwargs):    # PPO.train samples rows here: remember them
                self.policy.aux_rows = torch.as_tensor(batch_inds, device=DEVICE)
                return get(batch_inds, *args, **kwargs)
            buf._get_samples = get_with_rows

    def _on_step(self):
        # SB3 calls this after env.step and BEFORE rollout_buffer.add: buffer.pos is this transition's row.
        if self.aux:
            info = self.locals["infos"][0]
            self.tilt[self.model.rollout_buffer.pos] = (abs(info["roll"]), abs(info["pitch"]))
        return True

    def _on_rollout_end(self):
        # SB3 calls this BEFORE PPO.train() on the same rollout: the aux head normalisation is ready in time.
        if self.aux:
            self._risk_step()
        self.rollouts += 1
        if self.rollouts % EVAL_EVERY == 0:
            self._validate()

    def _risk_step(self):
        buf, enc = self.model.rollout_buffer, self.policy.features_extractor
        obs = {k: torch.as_tensor(v[:, 0], device=DEVICE) for k, v in buf.observations.items()}
        y_now = now(obs).cpu().numpy()                         # (N, 6) metres, this step
        starts = buf.episode_starts[:, 0]
        fut = future(np.concatenate([y_now, self.tilt.max(1, keepdims=True)], 1), starts)   # (N, 7) next second
        labels = np.concatenate([y_now, self.tilt, fut], 1)    # (N, 15) = aux.AUX_NAMES
        yn = fut                                               # (N, 7) = aux.RISK_NAMES
        self.rough_now += [v for v in y_now[:, CENTRE] if np.isfinite(v)]
        if self.rollouts == 0:                                 # fix each head's target mean / SD once
            for head, t in ((self.policy.aux_head, labels), (self.head, yn)):
                head.mean.copy_(torch.as_tensor(np.nanmean(t, 0)))
                head.scale.copy_(torch.as_tensor(np.maximum(np.nanstd(t, 0), 0.01)))
            self.policy.aux_on = AUX_MODE == "joint"           # joint: aux loss from the first PPO update
            print("[aux targets]", AUX_NAMES, "\n  mean", self.policy.aux_head.mean.cpu().numpy().round(3),
                  "\n  SD  ", self.policy.aux_head.scale.cpu().numpy().round(3), flush=True)
        self.policy.aux_labels = torch.as_tensor(labels, dtype=torch.float32, device=DEVICE)
        if AUX_MODE == "sep":                                  # v1-style dedicated encoder steps
            for _ in range(AUX_STEPS):
                i = torch.as_tensor(self.rng.randint(len(labels), size=AUX_BATCH), device=DEVICE)
                la = mse(self.policy.aux_head, enc({k: v[i] for k, v in obs.items()}), self.policy.aux_labels[i])
                self.aux_opt.zero_grad(set_to_none=True)
                (A.AUX_W * la).backward()
                self.aux_opt.step()
                self.policy.aux_log.append(la.item())
        with torch.no_grad():
            z = enc(obs)                                       # detached: the risk head never trains z
        y = torch.as_tensor(yn, dtype=torch.float32, device=DEVICE)
        losses = []
        for _ in range(RISK_STEPS):
            i = torch.as_tensor(self.rng.randint(len(y), size=RISK_BATCH), device=DEVICE)
            l = pinball(self.head, z[i], y[i])
            self.opt.zero_grad(set_to_none=True)
            l.backward()
            self.opt.step()
            losses.append(l.item())
        with torch.no_grad():
            self.rough_pred.append(self.head(z)[:, CENTRE].cpu().numpy())
        self.rough_pred = self.rough_pred[-CAL_ROLLOUTS:]
        if self.policy.aux_log:
            self.logger.record("aux/loss", float(np.mean(self.policy.aux_log)))
            self.policy.aux_log.clear()
        self.logger.record("aux/risk_pinball", float(np.mean(losses)))

    def _validate(self):
        score = success_rate(self.model, self.env, self.val, VAL_RESET_SEED)
        self.logger.record("val/success", score)
        print(f"[val] {self.num_timesteps}: {score:.3f} (best {max(score, self.best):.3f})", flush=True)
        if score > self.best:                                  # overwrite: only the best is kept
            self.best = score
            path = os.path.join(HERE, "models", f"best_{self.name}")
            self.model.save(path + ".zip")
            if self.aux:
                torch.save({"head": self.head.state_dict(), "tau": A.TAU, "aux_w": A.AUX_W, "aux_mode": AUX_MODE, "risk_names": A.RISK_NAMES,
                            "rough_max": float(np.percentile(np.concatenate(self.rough_pred), ROUGH_PCT)),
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
    policy = AuxPolicy if a.run == "ppo_aux" else "MultiInputPolicy"
    model = PPO(policy, env, seed=a.seed, device=DEVICE, verbose=0,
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
