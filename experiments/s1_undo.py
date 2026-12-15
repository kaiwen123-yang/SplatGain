"""One-write reversals within three retrospectively chosen failure windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from s1_delay import ROOT, CLIPS, FORCE, SIMPLE, Replay, load, policies, scaled
from s1_horizon import measure
from splatgain.real.mapping import State

CASES = (("vista_new","0012",4,7),("vista","0044",25,31),("vista","0048",25,31))


def trial(args):
    work,(key,uid,short,long) = args
    folder = work/CLIPS[key]
    rep = Replay(folder/"sequence.json",folder/"tx02","cpu")
    origin = rep.frames[0].pose[:3,3]
    q = next(scaled(f,origin) for f in rep.queries if f.uid==uid)
    seq = [scaled(f,origin) for f in rep.frames if f.time<q.time]
    old = next(r for r in load(ROOT/"results/s1/horizon.json")["clips"][key] if r["query"]==uid)
    methods = policies(key)
    start = len(seq)-long
    size = long-short
    base = State.empty()
    for i,f in enumerate(seq):
        if i==start:
            anchor = base
        base = methods[SIMPLE].update(base,f)
    if base.fingerprint!=old["base_hash"]:
        raise AssertionError("reference state changed")
    depth = rep.mapper(base.points,q.K,q.pose,q.size)[0][...,4]
    full = (1<<size)-1
    masks = sorted({0,full,*[1<<j for j in range(size)],*[full^(1<<j) for j in range(size)]})
    rows = {}
    for mask in masks:
        state = anchor
        for k,f in enumerate(seq[start:]):
            active = k>=size or bool(mask & (1<<k))
            policy = methods[FORCE if active else SIMPLE]
            state = policy.update(state,f)
            if bool(policy.used_model)!=active:
                raise AssertionError("model activation differs")
        record = dict(hash=state.fingerprint,scores=measure(rep,q,state,depth))
        if mask in (0,full) and record!=old[str(long if mask else short)]:
            raise AssertionError("endpoint mismatch")
        rows[str(mask)] = record
    def net(mask):
        a = np.array(rows[str(mask)]["scores"]["full_10"])
        return int(a[:,1].sum()-a[1].sum())
    effects = {f.uid:[net(1<<k)-net(0), net(full^(1<<k))-net(full)]
               for k,f in enumerate(seq[start:start+size])}
    print(key,uid,net(0),net(full),effects,flush=True)
    return dict(scene=key,uid=uid,short=short,long=long,effects=effects,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    with ProcessPoolExecutor(3) as pool:
        cases = list(pool.map(trial,[(args.work,c) for c in CASES]))
    result = dict(scope="Post-hoc failure localization only, scale=.256, all later candidates reselected.",
                  effects="10cm net correct: single insertion minus short, single omission minus long",
                  bits="least significant bit first in chronological order",cases=cases)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
