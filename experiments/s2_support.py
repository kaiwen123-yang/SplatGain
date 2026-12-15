"""Post-hoc measurement audit. Choices are held fixed; no fitting or label selection."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s1_supervision import (POLICIES,CLIPS,states,poses,bonn_queries,
                                        extra_depth,groups,trial,depth)
from experiments.s2_inputs import write
from splatgain.reliability import NAMES, Measurement, support, valid


def signs(a,b,z):
    z = z.astype(float)
    return (np.abs(b.astype(float)-z)<=.10).astype(int)-(np.abs(a.astype(float)-z)<=.10).astype(int)


def metrics(x,y,w):
    changed = (x!=0)|(y!=0)
    return np.array([w.sum(),w@x,w@y,w@np.abs(x-y),w@changed,w@(x*y<0),w@(x!=0),w@(y!=0)])


def run(name,work,prev,old):
    torch.set_num_threads(1)
    factor = 1. if name=="bonn" else .256
    seq,frames,base,prefixes = states(work/CLIPS[name]/"sequence.json",factor)
    if seq.sha!=prev["manifest"] or [m.fingerprint for m,_ in prefixes]!=prev["states"]:
        raise ValueError("changed map stream")
    raw = bonn_queries(seq) if name=="bonn" else {r["id"]:extra_depth(seq,r) for r in seq.queries}
    queries = poses(seq.scoring(),base,factor)
    all_scores = {k:[] for k in POLICIES}
    events = []
    for i,((m,flags),q) in enumerate(zip(prefixes,queries,strict=True)):
        rec = prev["events"][i]
        z = raw[q.uid]
        if sha256(z.tobytes()).hexdigest()!=old["extra_depth_sha256"][q.uid]:
            raise ValueError("raw measurement drift")
        hist = frames[3*i:3*i+3]
        w = support(Measurement(q.time,q.K,q.pose,z),
                    [Measurement(f.time,f.K,f.pose,f.depth) for f in hist])
        common = valid(z)&(q.depth>0)
        region = groups(m,flags["edge"],hist[-1])
        a = depth(m,q)
        event = dict(uid=q.uid,n=int(common.sum()),mass=w[common].astype(float).sum(0).tolist(),scores={})
        for k in POLICIES:
            action = np.array(list(map(int,rec["rows"][k]["actions"])))
            edited = trial(m,region,action)
            if q.uid!=rec["uid"] or edited.fingerprint!=rec["rows"][k]["state"]:
                raise ValueError("action mismatch")
            b = depth(edited,q)
            x,y = signs(a,b,z)[common], signs(a,b,q.depth)[common]
            value = np.stack([metrics(x,y,v) for v in w[common].T.astype(float)])
            expected = old["events"][i]["scores"][k]["query"]
            if (x.sum()!=expected["raw_common"][3] or y.sum()!=expected["ref_common"][3]
                    or len(x)!=expected["raw_common"][0]):
                raise ValueError("support mismatch")
            all_scores[k].append(value)
            event["scores"][k] = value.round(5).tolist()
        events.append(event)
    result = {}
    for k,vs in all_scores.items():
        table = np.sum(vs[:-1],0)
        # Control: uniformly discount each event to the identical retained mass.
        matched = np.sum([v[:,0:1]/v[0,0]*v[0:1] for v in vs[:-1]],0)
        result[k] = dict(weighted=table.tolist(),uniform=matched.tolist())
    print(name,np.array(result["both"]["weighted"])[:,:5].round(2),flush=True)
    return dict(manifest=seq.sha,paired=len(events)-1,events=events,paired_scores=result)


def task(item):
    return run(*item)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh output")
    prev,old = [json.loads((ROOT/f"results/s1/{k}.json").read_bytes())["clips"]
                for k in ("patch","supervision")]
    inputs = [(name,a.work,prev[name],old[name]) for name in CLIPS]
    with ProcessPoolExecutor(3) as pool:
        clips = dict(zip(CLIPS,pool.map(task,inputs),strict=True))
    write(a.output,dict(scope="40x30 paired raw vs reference. Offline only. Last event excluded from paired totals.",
                        names=NAMES,metrics=["mass","raw_net","ref_net","absolute_disagreement",
                        "changed_union","opposite","changed_raw","changed_reference"],clips=clips))
