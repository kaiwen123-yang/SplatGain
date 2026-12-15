"""For each query, switch from simple selection to B2 for exactly the last k writes."""
import argparse
import json
from pathlib import Path
from s1_delay import ROOT, SIMPLE, FORCE, CLIPS, FACTOR, load, Replay, scaled, factual, policies
from splatgain.decision import transitions
from splatgain.real.metrics import _edges


def measure(r, q, state, old):
    image = r.mapper(state.points, q.K, q.pose, q.size)[0][...,4]
    masks = dict(full=q.depth>0, object=(q.depth>0)&q.mask,
                 edge=_edges(q.depth,q.depth>0,.1))
    return {f"{k}_{cm}":transitions(old[v],image[v],q.depth[v],cm/100).tolist()
            for k,v in masks.items() if v.any() for cm in (10,5)}


def delta(row, key):
    t = row[key]["scores"]["full_10"]
    return sum(r[1] for r in t)-sum(t[1])


def run(root,name,gate,delay):
    folder = root/CLIPS[name]
    r = Replay(folder/"sequence.json",folder/"tx02","cpu")
    origin = r.frames[0].pose[:3,3]
    frames = [scaled(f,origin) for f in r.frames]
    qs = [scaled(q,origin) for q in r.queries]
    p = policies(name)
    base,_,_ = factual(r,frames,p,gate)
    forced = [base[0]]
    for f in frames:
        forced.append(p[FORCE].update(forced[-1],f))
    if forced[-1].fingerprint != gate["final_hash"][FORCE]:
        raise ValueError("different full-policy endpoint")
    records = []
    for j,q in enumerate(qs):
        n = (j+1)*3
        if not frames[n-1].time<q.time or (n<len(frames) and q.time>=frames[n].time):
            raise ValueError("chronology mismatch")
        old = r.mapper(base[n].points,q.K,q.pose,q.size)[0][...,4]
        row = dict(query=q.uid, n=n, base_hash=base[n].fingerprint)
        for k in (1,4,7,13,19,25,31):
            if k>=n:
                continue
            state = base[n-k]
            for f in frames[n-k:n]:
                state = p[FORCE].update(state,f)
                if not p[FORCE].used_model:
                    raise ValueError("intervention inactive")
            row[str(k)] = dict(hash=state.fingerprint, scores=measure(r,q,state,old))
        row["all"] = dict(hash=forced[n].fingerprint, scores=measure(r,q,forced[n],old))
        if delta(row,"all")!=gate["prefix"][j]["10"]["full"][FORCE]["net"]:
            raise ValueError("full policy drift")
        if delta(row,"1")!=delay[j]["immediate"]["10"]["net"]:
            raise ValueError("one-step drift")
        if j and delta(row,"4")!=delay[j-1]["new"]["10"]["total"]["net"]:
            raise ValueError("four-step drift")
        records.append(row)
    print(name,flush=True)
    for h in (4,7,13,19,25,31):
        rows = [row for row in records if str(h) in row]
        if rows:
            print(h,len(rows),{k:sum(delta(row,k) for row in rows)
                       for k in ("1","4","7","13","19","25","31","all") if k in rows[0]},flush=True)
    return records


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    gate = load(ROOT/"results/s1/gate.json")
    delay = load(ROOT/"results/s1/delay.json")
    if gate["translation_scale"]!=FACTOR or delay["translation_scale"]!=FACTOR:
        raise ValueError("changed translation scale")
    data = dict(scale=FACTOR, scope="Last k eligible writes forced, from factual simple state. Query before future data.",
                order=["near","correct","far","miss"], clips={name:run(args.work,name,record,delay["clips"][name])
                    for name,record in gate["clips"].items()})
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
