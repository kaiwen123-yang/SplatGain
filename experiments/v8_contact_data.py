"""Development source preparation. The only supervision entry accepts the twenty fitting objects."""
import json
import os
import sys

import numpy as np
import torch
from experiments.v4_queue import ROOT, run, atomic, sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import gpu, init, parts
from experiments.v8_transfer import TRAIN, VALID, NAMES, SITES, DEST, source, queries
from experiments.v8_expose import stream
from experiments.v8_table import DEST as ORIGINAL
from splatgain.v8_groups import pack
from splatgain.v8_witness import evidence

HERE = ROOT/"contact_data"
CHECK = (*VALID, *SITES)
ALL = (*NAMES, *SITES)
assert len(ALL)==28 and len(set(ALL))==28 and not set(CHECK).intersection(TRAIN)


def target(s):
    if s not in TRAIN:
        raise ValueError("no supervision outside the optimization group")
    obs = list(queries(s))
    assert len(obs)==6
    V = torch.tensor(np.linalg.inv(np.stack([v[0] for v in obs])).astype("f"))
    K = torch.tensor(obs[0][3], dtype=torch.float32)
    assert all(np.array_equal(obs[0][3],v[3]) for v in obs)
    K[:2,2] += .5
    color = torch.tensor(np.stack([v[1] for v in obs]), dtype=torch.uint8)
    depth = torch.tensor(np.stack([v[2] for v in obs]),dtype=torch.float32)
    mask = torch.tensor(np.stack([v[6] for v in obs]),dtype=torch.bool)
    valid = torch.tensor(np.stack([v[4][0] for v in obs]),dtype=torch.bool)
    records = []
    for cam, item in enumerate(obs):
        for radius in (3,7):
            q = item[5][radius]
            pivot = q.pivots[q.centers]
            a = pivot[:,None] + np.asarray([-1,0,1])[None]*q.steps[:,None]
            hit = mask[cam].numpy().ravel()[a]
            v = hit[:,1]&~hit[:,0]&~hit[:,2]
            records.append(torch.tensor(a[v]+cam*480*640,dtype=torch.long))
    return dict(V=V, K=K, rgb=color, z=depth, mask=mask, valid=valid, triples=torch.cat(records))


def base(s):
    if s not in ALL:
        raise ValueError("unsupported scene")
    root = (ORIGINAL if s in SITES else DEST)/s
    ref, = [q for q in json.loads((root/"sealed.json").read_text()) if q["arm"]=="outline24"]
    path = root/"outline24.bin"
    assert sha(path) == ref["field"]
    return path.read_bytes()


@torch.inference_mode()
def build(s):
    init()
    data = base(s)
    old,extra = [gpu(v)for v in parts(data)]
    t,k,z,c = stream(s) if s in SITES else source(s)[0]
    labels = (torch.arange(len(t),device=t.device)>=len(t)//2).long()
    use, = torch.where(extra[:,10] > 0)
    g = extra[use]
    ev = evidence(torch.cat([old,g]),t,k,z,c,labels,count=min(len(t)//2,8))
    a,b = ev.split((len(old),len(g)))
    batch = pack(old,g,a,b,t,k,z,c,cap=8)
    batch["ids"][...,1] = use[batch["ids"][...,1]]
    dest = HERE/s
    dest.mkdir(exist_ok=False,parents=True)
    torch.save({k:v.cpu()for k,v in batch.items()},dest/"source.pt")
    indices = batch["ids"][...,1]
    n = len(extra)//2
    assert (extra[indices,10]>0).all()
    rec = dict(scene=s, frames=len(t), groups=len(indices), old=len(old), front=n, rear=len(extra)-n,
               old_used=batch["ids"][...,0].unique().numel(),front_used=indices[indices<n].unique().numel(),
               rear_used=indices[indices>=n].unique().numel(), roles="fit" if s in TRAIN else "review")
    if s in TRAIN:
        labels = target(s)
        torch.save(labels,dest/"target.pt")
    atomic(dest/"ready.json",dict(inputs={f.name:sha(f)for f in dest.iterdir()},meta=rec))
    save("contact_data_"+s,[rec])


def load(s, supervised=False):
    if s not in ALL or (supervised and s not in TRAIN):
        raise ValueError("training boundary")
    d = HERE/s
    record = json.loads((d/"ready.json").read_text())
    assert record["meta"]["scene"]==s
    def tensor_file(f):
        assert sha(d/f) == record["inputs"][f]
        return {k:v.cuda()for k,v in torch.load(d/f, weights_only=True, map_location="cpu").items()}
    raw = base(s)
    pair = tuple(gpu(p)for p in parts(raw))
    x = tensor_file("source.pt")
    assert set(x) == {"x","r","j","b","ids","direction","camera"}
    y = tensor_file("target.pt") if supervised else None
    return raw,pair,x,y


def launch():
    jobs = {}
    for s in ALL:
        files = ["source.pt","ready.json"]
        if s in TRAIN:
            files.append("target.pt")
        jobs[s] = (set(),"v8_contact_data",[s],[*(f"contact_data/{s}/{f}"for f in files),
                                                   f"results/contact_data_{s}.csv"])
    run("contact_data",jobs,6)
    save("contact_data",[v for s in ALL for v in read(ROOT/f"results/contact_data_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        launch()
