"""Continuous camera/old-surface/birth transactions on either frozen camera set."""
from pathlib import Path
from hashlib import sha256
import sys
import os
import json
import time
import tempfile
import cv2
import torch
import numpy as np

from experiments.v3p_protocol import DATA, sequence, features, SeedMap, Origins, Ledger, digest
from experiments.v3p_stream import checkpoint, save
from experiments.v3u_stream import decide
from experiments.v3u_forks import append, packet, settle, apply, commit_sources, camera
from experiments.v3v_roll import inherited, HIST
from splatgain.v3_learn_data import packed
from splatgain.v3p_rays import prepare
from splatgain.v3r_policy import fit, charge
from splatgain.v3u_local import NAMES


def policy(arm, seed):
    if arm in ("anchor","fusion"):
        return None, "direct"
    if arm in ("joint","pool","noregret"):
        return inherited(arm,seed), digest(HIST / "fit" / f"{arm}_{seed}/model.pt")
    from experiments.v3v_train import load
    return load(arm, seed)


def transaction(old, state, book, ledger, fr, prev, mid, end, net, arm):
    if end is not None:
        p, w, g = packet(old,state,ledger,book,fr,prev,mid)
    else:
        raw = features(ledger,book,old,state,fr,prev)
        w, g = raw["x"]["old"], None
        p = prepare(packed(state.field),raw["x"],raw["rev"],raw["prior"],raw["src"],w)
        p.inputs["allow"].zero_()
    if end is None or arm in ("anchor","joint","pool","noregret"):
        plan, par, choice, margin, _, _, base, _ = decide(p,net,fr,mid,w,g,arm,end is None)
    else:
        from experiments.v3v_train import propose
        plan, par, choice, margin, base = propose(net,p,fr,mid,w,g)
    assert charge(plan)==64
    if end is None:
        kept = plan
        out = fit(p,"ddd",plan,par,g,True)
    else:
        kept,out,*_ = settle(state,p,g,plan,par,base,mid,end,True)
        assert charge(kept)==48
    updated = apply(state,p.x,out)
    commit_sources(ledger,book,p.x,out)
    assert len(book.last) == len(updated.counts)
    record = dict(index=int(fr.uid),selected=NAMES[choice],margin=margin,tail=int(end is None),
                  writes=charge(plan),kept=charge(kept),children=len(out["children"]),
                  restored=int(out["revoke"].sum()),changed=int((kept!=base).sum()),
                  source=sha256(p.x["ids"].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest())
    return updated,record,plan,kept,out


@torch.inference_mode()
def run(s, arm, seed):
    d = DATA / f"maps/{s}/{arm}_{seed}"
    d.parent.mkdir(parents=True,exist_ok=True)
    net, sha = policy(arm,seed)
    if d.exists():
        r = json.loads((d/"done.json").read_text())
        assert r["model"] == sha and r["track_sha"] == digest(DATA / f"tracks/{s}.csv")
        assert r["output_sha"] == SeedMap.load(d/"map.npz").fingerprint
        return
    start = time.perf_counter()
    stamp, seq = sequence(s)
    ids = list(seq)
    state, book, ledger = SeedMap(max_additions=3072), Origins(), Ledger()
    loaded = time.perf_counter()
    logs, plans, keeps, poses = [], [], [], []
    for t, i in enumerate(ids):
        fr = seq[i]
        if arm=="fusion":
            state.update(fr)
            continue
        if t and t%2==0:
            continue
        old = state
        state = append(old,ledger,book,i,fr)
        if not t:
            prev = fr
            continue
        mid = seq[ids[t+1]] if t+1<len(ids) else None
        end = seq[ids[t+2]] if t+2<len(ids) else None
        state, report, plan, kept, out = transaction(old,state,book,ledger,fr,prev,mid,end,net,arm)
        assert report["index"]==i
        logs.append(report)
        plans.append(plan.numpy().astype("i1"))
        keeps.append(kept.numpy().astype("i1"))
        poses.append(out["pose"].numpy())
        if mid is not None:
            prev = camera(mid,out["delta"])
            state = append(state,ledger,book,ids[t+1],prev)
    if net is not None:
        torch.cuda.synchronize()
    finished = time.perf_counter()
    assert state.frames == len(ids)
    if arm != "fusion":
        assert len(logs)==len(ids)//2 and sum(r["tail"] for r in logs)==1
    with tempfile.TemporaryDirectory(dir=d.parent) as tmp:
        p = Path(tmp)
        checkpoint(p / "map.npz", state)
        if logs:
            save(p/"events.csv",logs)
            np.savez_compressed(p/"decisions.npz",actions=plans,kept=keeps,pose=poses)
        key = state.fingerprint
        assert SeedMap.load(p/"map.npz").fingerprint == key
        info = dict(scene=s, arm=arm, seed=seed, model=sha, track_sha=stamp, output_sha=key,
                    writes=state.frames, points=len(state.counts), calls=len(logs),
                    switches=sum(u["selected"]!="D" for u in logs),
                    map_bytes=(p/"map.npz").stat().st_size, load_s=loaded-start, update_s=finished-loaded,
                    writer=digest(Path(__file__)))
        save(p/"sealed.csv",[info])
        (p/"done.json").write_text(json.dumps(info))
        p.rename(d)
    print("sealed",s,arm,seed,info["update_s"],key,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
