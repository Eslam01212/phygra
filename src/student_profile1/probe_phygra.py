#!/usr/bin/env python3
"""Optional physical probes on synthetic selected-Profile-corrupted Gazebo trajectories.
Targets are simulation odometry and corrupted LiDAR/depth estimates, not
independent physical terrain ground truth.
"""
import glob, os, argparse
from pathlib import Path
import numpy as np
import torch
from nets_student import StudentFusion

parser = argparse.ArgumentParser(description="Physical representation probes for PHyGRA")
parser.add_argument("--mode", type=int, choices=(1, 2, 3), required=True)
PROFILE = parser.parse_args().mode
TAG = os.getenv("PHYGRA_TAG", "all")
RUN = Path(__file__).resolve().parent / "phygra_runs" / f"profile{PROFILE}"
EXPERIMENT = RUN if TAG == "all" else RUN / "ablations" / TAG
TMP = str(RUN / "dataset")
CKPT = str(EXPERIMENT / "models" / "student_fusion.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def r2(a, b):
    return 1-((a-b)**2).sum(axis=0)/np.maximum(((a-a.mean(0))**2).sum(0), 1e-8)


def fit_predict(x, y, tr, te):
    mean, sd = x[tr].mean(0), x[tr].std(0)+1e-5
    x = (x-mean)/sd
    xt, xv = np.c_[x[tr], np.ones(len(tr))], np.c_[x[te], np.ones(len(te))]
    regular = np.eye(xt.shape[1])
    regular[-1, -1] = 0
    w = np.linalg.solve(xt.T@xt+10*regular, xt.T@y[tr])
    return r2(y[te], xv@w)


def main():
    paths = sorted(glob.glob(f"{TMP}/rp_*.npy"))
    if not paths:
        raise FileNotFoundError(TMP)
    if not os.path.isfile(CKPT):
        ckpts = sorted(glob.glob(str(EXPERIMENT / "checkpoints" / "student_fusion_ep*.pt")))
        if not ckpts:
            raise FileNotFoundError(CKPT)
        path = ckpts[-1]
    else:
        path = CKPT
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sample = np.load(f"{TMP}/l0_00000.npy")
    prop = np.load(f"{TMP}/p0_00000.npy")
    model = StudentFusion(ckpt["z_dim"], ckpt["feat_dim"],
                          sample.shape[1], prop.shape[1]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    starts, dynamics, targets, ids = [], [], [], []
    with torch.no_grad():
        for path in paths:
            tail = os.path.basename(path)[3:]
            def load(k):
                return np.load(f"{TMP}/{k}_{tail}")
            t = load("rp")
            if len(t) == 0:
                continue
            z = []
            for suffix in ('0', '1'):
                features = [torch.as_tensor(load(k+suffix), device=DEVICE)
                            for k in ('d', 'l', 'p')]
                z.append(model(*features)[0].cpu().numpy())
            starts.append(z[0])
            dynamics.append(z[1]-z[0])
            targets.append(t)
            ids.append(load('rseg'))
    z0, dz, physical, seg = [np.concatenate(v) for v in
                            (starts, dynamics, targets, ids)]
    batches = (seg//10_000).astype(int)
    choices = np.unique(batches)
    if len(choices) >= 2:
        tr, te = np.flatnonzero(batches != choices[-1]), np.flatnonzero(batches == choices[-1])
        print('[split] final synthetic rollout batch held out from probe fitting (NOT encoder training)')
    else:
        n = len(seg)
        tr, te = np.arange(int(.7*n)), np.arange(int(.8*n), n)
        print('[split] chronological 70/10/20; NOT independent-trajectory verified')
    for label, x, y in (
            ('SE(2) motion [dx,dy,dtheta]', dz, physical[:, :3]),
            ('LiDAR [left,front,right] (m)', z0, physical[:, 3:6]),
            ('Depth variability SD (m)', z0, physical[:, 9:10])):
        good = np.isfinite(y).all(1)
        train, test = tr[good[tr]], te[good[te]]
        if len(train) < 100 or len(test) < 30:
            print(label, ': insufficient valid observations')
            continue
        score = fit_predict(x, y, train, test)
        print(label, 'held-out R2 =', np.round(score, 3))
    # Temporal continuity: adjacent observations should usually be closer in z.
    near = np.flatnonzero(np.diff(seg) == 0)
    far = near[near + 10 < len(z0)]
    far = far[seg[far] == seg[far+10]]
    if len(near) and len(far):
        d_near = np.linalg.norm(z0[near+1]-z0[near], axis=1).mean()
        d_far = np.linalg.norm(z0[far+10]-z0[far], axis=1).mean()
        print(f'Temporal continuity: 1-step={d_near:.3f}, 10-step={d_far:.3f} (not a proof)')


if __name__ == '__main__':
    main()
