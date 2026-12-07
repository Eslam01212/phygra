"""v2 auxiliary parts, in their own module so PPO.save / PPO.load can find AuxPolicy by name.

AuxPolicy   PPO policy whose aux loss (z -> CURRENT clearance / roughness) is added to the PPO loss on the
            SAME minibatch, with the SAME Adam optimizer and grad clipping (joint training).
            v1 ran 32 extra Adam steps on the encoder after each rollout with a second optimizer, which
            moved z under the actor / critic heads between PPO updates (more timeouts than plain ppo).
RiskHead    z.detach() -> WORST clearance / roughness over the next second, trained with a QUANTILE
            (pinball) loss: low quantile of clearance, high quantile of roughness. v1 used MSE, i.e. the
            mean, which under-predicts the danger about half the time. The shield needs the bad case.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from physics import now, NAMES

AUX_W = 0.5                          # aux loss weight inside the PPO loss (env AUX_W overrides, see train.py)
TAU = [0.1, 0.1, 0.1, 0.9, 0.9, 0.9]  # risk quantiles: clearance low (10%), roughness high (90%)


class AuxHead(nn.Module):
    """z -> 6 targets in metres (physics.NAMES). `mean`, `scale` are set once from the first rollout."""
    def __init__(self, z_dim=64, n=len(NAMES)):
        super().__init__()
        self.lin = nn.Linear(z_dim, n)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, z):
        return self.lin(z) * self.scale + self.mean


RiskHead = AuxHead  # same shape; only the loss differs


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
    evaluate_actions() keeps the minibatch, and the optimizer's zero_grad() (called right before
    loss.backward() in PPO.train) back-propagates the aux loss into the freshly zeroed grads.
    The PPO loss is then added on top, clipped together, and one Adam step updates everything."""

    def _build(self, lr_schedule):
        self.aux_head = AuxHead(self.features_dim)            # before super()._build: in the optimizer
        super()._build(lr_schedule)
        self.aux_on, self.aux_w, self.aux_log, self._aux_obs = False, AUX_W, [], None
        zero_grad = self.optimizer.zero_grad

        def zero_grad_with_aux(*args, **kwargs):
            zero_grad(*args, **kwargs)
            if self._aux_obs is not None:
                obs, self._aux_obs = self._aux_obs, None
                with torch.no_grad():
                    y = now(obs)
                la = mse(self.aux_head, self.features_extractor(obs), y)
                (self.aux_w * la).backward()
                self.aux_log.append(la.item())

        self.optimizer.zero_grad = zero_grad_with_aux

    def evaluate_actions(self, obs, actions):
        if self.aux_on and torch.is_grad_enabled():
            self._aux_obs = obs
        return super().evaluate_actions(obs, actions)
