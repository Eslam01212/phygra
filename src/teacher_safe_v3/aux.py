"""v3 auxiliary parts, in their own module so PPO.save / PPO.load can find AuxPolicy by name.

AuxPolicy   PPO policy whose aux loss is added to the PPO loss on the SAME minibatch, with the SAME Adam
            optimizer and grad clipping (joint training, as in v2). New in v3: the aux head predicts 15
            targets (AUX_NAMES), not only the 6 current values:
              - current clearance L/F/R + roughness L/C/R            (v2 had only these; they are a direct
                function of the input, so they teach z little that PPO could not compute itself)
              - privileged tilt |roll|, |pitch| after the action    (IMU, not in the observation)
              - worst clearance / roughness over the NEXT second   (v2 learned these only on detached z)
              - worst tilt over the next second
            Targets that need the IMU or the future come from the rollout buffer: train.py computes them
            once per rollout (aux_labels) and tells the policy which buffer rows each minibatch holds.
RiskHead    z.detach() -> worst clearance / roughness / tilt over the next second, quantile (pinball) loss
            (low quantile of clearance, high quantile of roughness and tilt). Shield only, never trains z.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from physics import NAMES

AUX_W = 0.5      # aux loss weight inside the PPO loss (env AUX_W overrides, see train.py)
AUX_NAMES = (NAMES + ["tilt_roll", "tilt_pitch"] + [f"fut_{n}" for n in NAMES] + ["fut_tilt"])  # 15
RISK_NAMES = ["fut_clr_left", "fut_clr_front", "fut_clr_right",
              "fut_rough_left", "fut_rough_centre", "fut_rough_right", "fut_tilt"]           # 7
TAU = [0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]   # risk quantiles: clearance low, roughness / tilt high
TILT = 6                                     # RiskHead column of the tilt


class AuxHead(nn.Module):
    """z -> n targets in physical units. `mean`, `scale` are set once from the first rollout."""
    def __init__(self, z_dim=64, n=len(AUX_NAMES)):
        super().__init__()
        self.lin = nn.Linear(z_dim, n)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, z):
        return self.lin(z) * self.scale + self.mean


class RiskHead(AuxHead):
    def __init__(self, z_dim=64, n=len(RISK_NAMES)):
        super().__init__(z_dim, n)


def mse(head, z, y):
    err = (head(z) - y) / head.scale
    ok = torch.isfinite(err)                                  # roughness may be NaN (sky / wall only)
    return (err[ok] ** 2).mean() if ok.any() else err.new_zeros(())


def pinball(head, z, y, tau=TAU):
    err = (y - head(z)) / head.scale                          # > 0: truth above the prediction
    t = torch.as_tensor(tau, dtype=err.dtype, device=err.device).expand_as(err)
    ok = torch.isfinite(err)
    loss = torch.maximum(t * err, (t - 1) * err)
    return loss[ok].mean() if ok.any() else err.new_zeros(())


class AuxPolicy(MultiInputActorCriticPolicy):
    """Adds `aux_w * aux_loss` to every PPO gradient step without copying SB3's PPO.train():
    evaluate_actions() keeps the minibatch (obs + buffer rows), and the optimizer's zero_grad() (called right
    before loss.backward() in PPO.train) back-propagates the aux loss into the freshly zeroed grads.
    The PPO loss is then added on top, clipped together, and one Adam step updates everything."""

    def _build(self, lr_schedule):
        self.aux_head = AuxHead(self.features_dim)            # before super()._build: in the optimizer
        super()._build(lr_schedule)
        self.aux_on, self.aux_w, self.aux_log = False, AUX_W, []
        self.aux_labels = None      # (N, 15) tensor for the current rollout, set by train.Callback
        self.aux_rows = None        # buffer rows of the minibatch being sampled, set by the buffer hook
        self._aux_batch = None
        zero_grad = self.optimizer.zero_grad

        def zero_grad_with_aux(*args, **kwargs):
            zero_grad(*args, **kwargs)
            if self._aux_batch is not None:
                obs, rows = self._aux_batch
                self._aux_batch = None
                la = mse(self.aux_head, self.features_extractor(obs), self.aux_labels[rows])
                (self.aux_w * la).backward()
                self.aux_log.append(la.item())

        self.optimizer.zero_grad = zero_grad_with_aux

    def evaluate_actions(self, obs, actions):
        if self.aux_on and self.aux_labels is not None and self.aux_rows is not None and torch.is_grad_enabled():
            self._aux_batch = (obs, self.aux_rows)
        return super().evaluate_actions(obs, actions)
