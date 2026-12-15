"""Produce local CPU/Torch inputs from existing development clips. No raw images copied."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s1_footprint import CLIPS, poses
from splatgain.anisotropic import Gaussians, Pinhole, Rigid, render, rigid, rotation_vector
from splatgain.real.sequence import Sequence
from splatgain.seedmap import SeedMap


def dense(field, K, T):
    """Independent dense autograd reference at the mapping resolution."""
    delta = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    R = delta.new_tensor(T[:3,:3].T)
    camera = rigid(delta).compose(Rigid(R, -R @ delta.new_tensor(T[:3,3])))
    w = torch.zeros_like(field.center, dtype=torch.double, requires_grad=True)
    params = {k:v.double().requires_grad_() for k,v in vars(field).items() if k not in ("ids","orientation")}
    varied = Gaussians(field.ids, orientation=rotation_vector(w) @ field.orientation.double(), **params)
    img = render(varied, camera, Pinhole(40,30,K[0,0],K[1,1],K[0,2],K[1,2]))
    y = torch.cat([img.rgb, img.depth_moment[...,None], img.opacity[...,None], img.surface_depth[...,None]], -1)
    upstream = np.random.default_rng(7181).standard_normal((30,40,5))
    (y[...,:5]*torch.from_numpy(upstream)).sum().backward()
    gradients = {f"grad_{k}":v.grad.numpy() for k,v in dict(**params, rotation=w, pose=delta).items()}
    return dict(dense=y.detach().numpy(), upstream=upstream, **gradients)


def export(root, folder, name, expected, factor):
    path = root/CLIPS[name]/"sequence.json"
    seq = Sequence(path,16)
    frames = seq.mapping()
    base = np.linalg.inv(frames[0].pose)
    frames = poses(frames,base,factor)
    frames[0] = replace(frames[0], pose=np.eye(4))
    mapper = SeedMap()
    for frame in frames:
        mapper.update(frame)
    if mapper.fingerprint!=expected:
        raise ValueError("wrong frozen terminal state")
    last = seq.queries[-1]
    T = base @ np.array(last["T_wc"])
    T[:3,3] *= factor
    K = np.array(last["K"])
    small = K.copy()
    small[:2,2] -= 7.
    small[:2] /= 16
    check = dense(mapper.field, small, T)
    data = {k:v.numpy() for k,v in vars(mapper.field).items()}
    with (folder/(name+".npz")).open("xb") as stream:
        np.savez(stream, **data, K=K, T=T, state=mapper.fingerprint, query=last["id"], **check)
    print(name, len(mapper.counts), mapper.fingerprint, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"work")
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    controls = json.loads((ROOT/"results/s1/footprint.json").read_text(encoding="utf8"))
    for name, clip in controls["clips"].items():
        export(args.root,args.folder,name,clip["views"][-1]["state"],clip["scale"])
