"""Leave-one-scene-out decision test. Next map frames teach, query frames only score."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_patch_data import states,CLIPS,poses
from splatgain.patch_model import PatchReader, choose
from splatgain.regional import groups, trial, deterministic
from splatgain.real.metrics import _edges
from splatgain.decision import transitions

SEEDS = (11,29,47)
KINDS = ("mlp","plain","geometry")
CENTRES = torch.tensor([(i%8,i//8) for i in range(48)],dtype=torch.float32)


def assemble(data, held):
    # The last snapshot in each scene has no next-map supervision.
    train = [d for name,d in data.items() if name!=held]
    x = torch.from_numpy(np.concatenate([d["features"][:-1] for d in train]))
    target = torch.from_numpy(np.concatenate([d["targets"] for d in train]))
    counts = torch.from_numpy(np.concatenate([d["counts"][:-1] for d in train]))
    y = target[...,2:].reshape(len(x),48,2,3,5)[...,:2].mean(2)
    return x, y, counts>0


def fit(train,kind,seed):
    x,y,valid = train
    torch.manual_seed(seed)
    model = PatchReader(kind)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(100):
        pred = model(x,CENTRES.expand(len(x),-1,-1))
        loss = torch.nn.functional.smooth_l1_loss(pred[valid],y[valid],beta=.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(models, d):
    features = torch.from_numpy(d["features"])
    counts = torch.from_numpy(d["counts"])
    actions = {"keep":np.zeros_like(d["counts"])}
    for i,k in enumerate(("shrink","attenuate","both"),1):
        actions[k] = np.where(counts.numpy()>0,i,0)
    for guarded,k in ((False,"geometry_sum"),(True,"guard")):
        actions[k] = deterministic(d["features"],guarded)
    corrupt = features.clone()
    corrupt[:,:,:2] = torch.roll(features[:,:,:2],shifts=19,dims=1)
    nohist = features.clone()
    nohist[:,:,:2] = 0
    times = {}
    for key,m in models.items():
        for prefix,x in [("",features),("masked_",nohist),("wrong_",corrupt)]:
            if prefix and m.kind!="geometry":
                continue
            pred = m(x,CENTRES.expand(len(x),-1,-1))
            actions[prefix+key] = choose(pred,counts).numpy()
        x = features[:1]
        with torch.no_grad():
            lat = []
            for _ in range(22):
                start = time.perf_counter_ns()
                choose(m(x,CENTRES[None]),counts[:1])
                lat.append((time.perf_counter_ns()-start)/1e6)
            times[key] = float(np.median(lat[2:]))
    return actions,times


def score(m,masks,frame,q,choices,i):
    region = groups(m,masks["edge"],frame)
    valid = q.depth>0
    areas = {"full":valid,"edge":valid&_edges(q.depth,valid,.10)}
    if q.mask is not None:
        areas["object"] = valid&q.mask
    stats = {}
    old = None
    original = m.fingerprint
    for name,actions in choices.items():
        selected = actions[i]
        field = trial(m,region,selected)
        flags = np.r_[selected,0][region]
        image = field.render(q)
        z = image.surface_depth.numpy()
        depth = np.where(z>0,z,np.inf)
        rgb = image.rgb.numpy()
        if name=="keep":
            old = depth
        if old is None:
            raise ValueError("missing factual baseline")
        rec = dict(actions="".join(str(n) for n in selected),changed=int((flags>0).sum()),
                   mse=float(np.mean((rgb-q.rgb)**2,dtype=float)),state=field.fingerprint)
        for area,mask in areas.items():
            for tol in (10,5):
                t = transitions(old[mask],depth[mask],q.depth[mask],tol/100) if mask.any() else np.zeros((4,4),int)
                rec[f"{area}_{tol}"] = t.tolist()
        stats[name] = rec
    if original!=m.fingerprint:
        raise AssertionError("trial corrupted the map")
    return dict(uid=q.uid,rows=stats)


def summarize(records):
    summary = {}
    for k in records[0]["rows"]:
        rows = [r["rows"][k] for r in records]
        item = dict(changed=sum(r["changed"] for r in rows),
                    psnr=float(-10*np.log10(np.mean([r["mse"] for r in rows]))))
        for key in rows[0]:
            if not key.endswith(("_5","_10")):
                continue
            table = np.sum([r[key] for r in rows],axis=0)
            item[key] = dict(delta=(table.sum(0)-table.sum(1)).tolist(),
                             gain=int(table[:,1].sum()-table[1,1]),harm=int(table[1].sum()-table[1,1]))
        summary[k] = item
    return summary


def run(args):
    data = {}
    for name in CLIPS:
        with np.load(args.folder/(name+".npz"),allow_pickle=False) as f:
            data[name] = dict(f)
    report = dict(scope="Reversible geometry on frozen 40x30 prefixes, next map supervision. No query training.",
                  order=["near","correct","far","miss"],steps=100,seeds=SEEDS,
                  actions=["keep","shrink","attenuate","both"],torch=str(torch.__version__),clips={})
    for name,folder in CLIPS.items():
        x = data[name]
        train = assemble(data,name)
        models = {f"{k}_{s}":fit(train,k,s) for k in KINDS for s in SEEDS}
        choices,times = predict(models,x)
        factor = 1. if name=="bonn" else .256
        seq,frames,base,prefixes = states(args.work/folder/"sequence.json",factor)
        if seq.sha!=str(x["sequence"]) or [m.fingerprint for m,_ in prefixes]!=x["states"].tolist():
            raise ValueError("state drift")
        # Evaluation process sees labels only after committing all actions for this fold.
        queries = poses(seq.scoring(),base,factor)
        rows = []
        for i,((m,mask),q) in enumerate(zip(prefixes,queries,strict=True)):
            if m.last_time>=q.time:
                raise AssertionError("future pose")
            rows.append(score(m,mask,frames[3*i+2],q,choices,i))
        summary = summarize(rows)
        report["clips"][name] = dict(manifest=seq.sha,states=x["states"].tolist(),
            params={k:sum(p.numel() for p in v.parameters()) for k,v in models.items()},
            train_frames=len(train[0]),active_train_regions=int(train[2].sum()),
            evidence_ms=x["ms"].tolist(),network_ms=times,events=rows,totals=summary)
        print(name,{k:v["full_10"]["delta"][1] for k,v in summary.items()},flush=True)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new path")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
