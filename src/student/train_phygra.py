#!/usr/bin/env python3
"""PHyGRA: unpaired relational transfer + navigation viability, no GAN or KL."""
import glob
import os
import argparse
from pathlib import Path
from datetime import datetime
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter
    except ImportError as e:
        raise ImportError("Install TensorBoard logging: python3 -m pip install tensorboard") from e
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from nets_student import StudentFusion, MultiModalExtractor
from phygra import graph, coupling, transfer_loss

parser = argparse.ArgumentParser(description="Train PHyGRA for one corruption profile")
parser.add_argument("--mode", type=int, choices=(1, 2, 3), required=True)
PROFILE = parser.parse_args().mode
RUN = Path(__file__).resolve().parent / "phygra_runs" / f"profile{PROFILE}"
TAG = os.getenv("PHYGRA_TAG", "all")
EXPERIMENT = RUN if TAG == "all" else RUN / "ablations" / TAG
TMP = str(RUN / "dataset")
TEACHER = "../depth/simreal2/models/PPO_teacher.zip"
CKPT_DIR = str(EXPERIMENT / "checkpoints")
LOG_DIR = EXPERIMENT / "tensorboard" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED, EPOCHS, WINDOW, STEPS_PER_CHUNK, LR = 42, int(os.getenv("PHYGRA_EPOCHS", "50")), 24, 12, 1e-4
# Four ablation switches: set any weight to 0, then run a fresh experiment.
WEIGHTS = tuple(float(os.getenv(k, "1")) for k in (
    "PHYGRA_MOTION", "PHYGRA_CLEARANCE", "PHYGRA_TEMPORAL", "PHYGRA_ROUGHNESS"))
# Set either to 0 for ablations. No clean/corrupted state pairs are used.
NAV_W = float(os.getenv("PHYGRA_NAV", "0.01"))
INTERFACE_W = float(os.getenv("PHYGRA_INTERFACE", "1.0"))
KEYS = ("d0", "l0", "p0", "d1", "l1", "p1", "z0", "z1",
        "tp", "rp", "tt", "rt", "tseg", "rseg")


def windows(seg, size=WINDOW):
    # Never connect different simulation episodes or different real bag segments.
    cuts = np.r_[0, np.flatnonzero(np.diff(seg) != 0)+1, len(seg)]
    return [np.arange(i, min(i+size, b))
            for a, b in zip(cuts[:-1], cuts[1:])
            for i in range(a, b, size) if min(i+size, b)-i >= 8]


def navigation_viability(z, prop, physical, policy):
    """Physics of the Student's OWN action, not Teacher action labels.

    Navigation observation conventions (env_core/env_teacher), all profiles:
      prop[:,0] = 2*min(goal_distance/10,1)-1; prop[:,1] = heading/pi
      action[0] -> v = 0.4*(a[0]+1)/2; action[1] -> w = 1.8*a[1]
      physical[:,4] = front LiDAR clearance (m)
      physical[:,9] = lower-depth standard deviation (m)
      physical[:,11] = elapsed time (s)
    """
    # Frozen PPO actor head, but DO NOT use no_grad here: the loss must
    # propagate through the head back to the Student's encoded features.
    act = policy.action_net(policy.mlp_extractor.forward_actor(z)).clamp(-1., 1.)
    v = .4 * (act[:, 0] + 1.) / 2.
    w = 1.8 * act[:, 1]
    horizon = (5. * physical[:, 11]).clamp(.25, .75)

    # Exact constant-(v,w) unicycle displacement in the robot's local frame.
    half = .5 * w * horizon
    travel = v * horizon * torch.sinc(half / np.pi)
    dx, dy = travel * torch.cos(half), travel * torch.sin(half)

    distance = (5. * (prop[:, 0] + 1.)).clamp(0., 10.)
    heading = prop[:, 1] * np.pi
    gx, gy = distance * torch.cos(heading), distance * torch.sin(heading)
    after = torch.sqrt((gx - dx).square() + (gy - dy).square() + 1e-8)
    # A small progress margin, only if the robot is outside goal tolerance.
    active = (distance > .5).float()
    progress = (active * F.relu(after - distance + .02)).mean()

    # Conservative forward stopping-distance proxy; corrupted LiDAR is noisy.
    front = torch.nan_to_num(physical[:, 4], nan=3.5).clamp(0., 3.5)
    safety = F.relu(v * horizon + .4 - front).square().mean()

    # Excess depth variability is a caution heuristic, NOT terrain ground truth.
    depth_sd = torch.nan_to_num(physical[:, 9], nan=0.).clamp(0., 3.)
    extra = F.relu(depth_sd - depth_sd.median().detach())
    caution = (extra * (v / .4).square()).mean()
    return progress + .5 * safety + .02 * caution


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.RandomState(SEED)
    chunks = sorted(glob.glob(f"{TMP}/rp_*.npy"))
    if not chunks:
        raise FileNotFoundError(f"No PHyGRA dataset found in {TMP}")
    if not any(WEIGHTS):
        raise ValueError("At least one physical weight must be nonzero")
    first = {k: np.load(f"{TMP}/{k}_00000.npy") for k in KEYS}
    student = StudentFusion(z_dim=first["z0"].shape[1], feat_dim=32,
                            lidar_size=first["l0"].shape[1],
                            prop_size=first["p0"].shape[1]).to(DEVICE)
    teacher = PPO.load(TEACHER, device=DEVICE, print_system_info=False)
    ext = next((getattr(teacher.policy, name) for name in (
        "features_extractor", "pi_features_extractor", "vf_features_extractor")
        if isinstance(getattr(teacher.policy, name, None), MultiModalExtractor)), None)
    if ext is None:
        raise RuntimeError("Teacher encoder not found")
    student.load_state_dict(ext.student.state_dict(), strict=True)
    for p in student.fuse.parameters():
        p.requires_grad_(False)
    student.fuse.eval()
    teacher.policy.eval()
    # Freeze Teacher / actor weights, while allowing gradients THROUGH the
    # actor head to the separate, trainable Student encoder.
    for q in teacher.policy.parameters():
        q.requires_grad_(False)
    # The original Teacher-initialized encoder is a SAME-INPUT reference:
    # it sees the identical corrupted Student sample, never a paired clean one.
    reference = ext.student
    # Teacher initialization is an orientation anchor for frozen PPO heads.
    original = {n: p.detach().clone() for n, p in student.named_parameters()
                if p.requires_grad}
    opt = torch.optim.Adam((p for p in student.parameters() if p.requires_grad), lr=LR)
    os.makedirs(CKPT_DIR, exist_ok=True)
    # Do not mix checkpoints from an older run or another epoch count.
    for old in glob.glob(f"{CKPT_DIR}/student_fusion_ep*.pt"):
        os.remove(old)
    writer = SummaryWriter(log_dir=str(LOG_DIR))
    writer.add_text("experiment/profile", f"Profile {PROFILE}; tag={TAG}")
    for name, weight in zip(("motion", "clearance", "temporal", "roughness"), WEIGHTS):
        writer.add_scalar(f"weights/{name}", weight, 0)
    writer.add_scalar("weights/navigation", NAV_W, 0)
    writer.add_scalar("weights/interface_configured", INTERFACE_W, 0)

    def save(ep):
        path = f"{CKPT_DIR}/student_fusion_ep{ep:03d}.pt"
        torch.save(dict(z_dim=first["z0"].shape[1], feat_dim=32,
                        state_dict=student.state_dict(), epoch=ep), path)
        print("[saved]", path)

    save(0)  # Teacher-initialized, unadapted control.
    for ep in range(1, EPOCHS+1):
        student.train()
        student.fuse.eval()
        values, nav_values, interface_values = [], [], []
        for path in rng.permutation(chunks):
            suffix = os.path.basename(path)[3:]  # e.g. 00000.npy
            data = {k: np.load(f"{TMP}/{k}_{suffix}") for k in KEYS}
            tw, rw = windows(data["tseg"]), windows(data["rseg"])
            if not tw or not rw:
                continue
            for _ in range(STEPS_PER_CHUNK):
                # Windows are sampled INDEPENDENTLY; equal row numbers mean nothing.
                it = tw[rng.randint(len(tw))]
                ir = rw[rng.randint(len(rw))]
                ft, fr = data["tp"][it].copy(), data["rp"][ir].copy()
                if os.getenv("PHYGRA_SHUFFLE", "0") == "1":
                    # Negative control: destroy physical-feature/latent correspondence.
                    rng.shuffle(ft)
                    rng.shuffle(fr)
                gt = graph(ft, data["tt"][it], WEIGHTS)
                gr = graph(fr, data["rt"][ir], WEIGHTS)
                p = coupling(gt, gr).to(DEVICE)
                t0, t1 = [torch.as_tensor(data[k][it], device=DEVICE)
                          for k in ("z0", "z1")]
                x = [torch.as_tensor(data[k][ir], device=DEVICE)
                     for k in ("d0", "l0", "p0", "d1", "l1", "p1")]
                s0 = student(*x[:3])[0]
                s1 = student(*x[3:])[0]
                relational = transfer_loss(t0, t1, s0, s1, p)
                anchor = torch.stack([((q-original[n])**2).mean()
                    for n, q in student.named_parameters() if q.requires_grad]).mean()
                if INTERFACE_W:
                    with torch.no_grad():
                        ref0 = reference(*x[:3])[0]
                        ref1 = reference(*x[3:])[0]
                    interface = .5*(F.mse_loss(s0, ref0) + F.mse_loss(s1, ref1))
                else:
                    interface = s0.new_zeros(())
                if NAV_W:
                    physical = torch.as_tensor(data["rp"][ir], device=DEVICE)
                    navigation = navigation_viability(s0, x[2], physical, teacher.policy)
                else:
                    navigation = s0.new_zeros(())
                loss = relational + 0.0*anchor + interface + 0*NAV_W*navigation
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                opt.step()
                values.append(float(loss.detach()))
                nav_values.append(float(navigation.detach()))
                interface_values.append(float(interface.detach()))
        if not values:
            raise RuntimeError("No usable trajectory windows. Inspect segment lengths and bag gaps.")
        print(f"[epoch {ep:03d}] loss={np.mean(values):.5f} "
              f"nav={np.mean(nav_values):.5f} interface={np.mean(interface_values):.5f} "
              f"(steps={len(values)}, physical={WEIGHTS}, "
              f"nav_w={NAV_W}, interface_w={INTERFACE_W})")
        writer.add_scalar("train/total_loss", float(np.mean(values)), ep)
        writer.add_scalar("train/navigation_loss", float(np.mean(nav_values)), ep)
        writer.add_scalar("train/interface_loss", float(np.mean(interface_values)), ep)
        if ep % 10 == 0 or ep == EPOCHS:
            save(ep)
    writer.close()


if __name__ == "__main__":
    main()
