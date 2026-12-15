"""Replay sealed cohort decisions on full-size views without changing the reference tracker."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import OUT,write,digest,FOLDS
from experiments.s2_evidence import Tiled,room
from experiments.s2_geometry import query_pose
from splatgain.birth import MENU,assignment,apply
from splatgain.real.metrics import _edges
from splatgain.decision import _states

LOCK = "1757f52fe0f432e1d5794dd363f65fea9f8e416214ff9d8ea99d0c19d4e4bdd2"


def plans(prefixes,frames,events):
    """Accumulate edits on disjoint ID ranges. Pose and centres remain those of the shared map."""
    methods = sorted(events[0]["choices"])
    codes = {k:np.zeros(len(prefixes[-1][0]["ids"]),np.int16) for k in ("keep",*methods)}
    axes = np.zeros((len(codes["keep"]),3,3))
    start = 0
    log = []
    for i,((field,region),e) in enumerate(zip(prefixes,events,strict=True)):
        n = len(field["ids"])
        if (not np.array_equal(field["ids"],np.arange(n)) or (region[:start]>=0).any()
                or digest(region)!=e["cohort_hash"] or e["after"]!=3*(i+1)
                or e["n"]!=int((region>=0).sum())):
            raise ValueError("ID drift or cohort overlap")
        axes[start:n] = frames[e["after"]-1].pose[:3,:3]
        row = {}
        for k in methods:
            code = assignment(region,np.array(list(map(int,e["choices"][k]))))
            codes[k][start:n] = code[start:n]
            row[k] = int(np.count_nonzero(code))
        log.append(row)
        start = n
    return axes,codes,log


def zones(q):
    valid = q.depth>0
    obj = q.mask&valid if q.mask is not None else np.zeros_like(valid)
    edge = _edges(q.depth,valid,.10)&valid
    return valid,edge[valid],obj[valid]


def counts(img,q,zone,old):
    valid,edge,obj = zone
    z = img[...,5][valid]
    z[z==0] = np.inf
    ref = q.depth[valid].astype(float)
    if not np.isfinite(img).all() or np.any(z<=0):
        raise ValueError("invalid projection")
    states = _states(z,ref,.10)
    before = states if old is None else old
    delta = (states==1).astype(int)-(before==1)
    r = np.r_[np.bincount(states,minlength=4),np.count_nonzero(_states(z,ref,.05)==1),
              (delta>0).sum(),(delta<0).sum(),delta[edge].sum(),delta[obj].sum()]
    return states,r,float(np.square(img[...,:3]-q.rgb).sum())


def run(name,work,backend,record):
    rec,seq,frames,states = room(work,name)
    if seq.sha!=record["manifest"]:
        raise ValueError("different sequence")
    axes,codes,changes = plans(states,frames,record["events"])
    queries = seq.scoring()
    if len(queries)!=len(states):
        raise ValueError("query count mismatch")
    output = dict(manifest=seq.sha,changed=changes,uid=[q.uid for q in queries])
    for clock in ("arrival","final"):
        per = {k:[] for k in codes}
        for i,q in enumerate(queries):
            if sum(f.time<q.time for f in frames)!=3*(i+1):
                raise ValueError("wrong decision time")
            current = states[i if clock=="arrival" else -1][0]
            n = len(current["ids"])
            pose = query_pose(q,rec,seq)
            zone = zones(q)
            old = None
            cache = {}
            for k,code in codes.items():
                # The final code vector is indexed only by IDs already born at this prefix.
                key = code[:n].tobytes()
                if key not in cache:
                    edited = apply(current,code[:n],axes[:n])
                    im,_,_ = backend(edited,q.K,pose,q.size)
                    state,stats,err = counts(im,q,zone,old)
                    if k=="keep":
                        old = state
                    cache[key] = (stats,err)
                per[k].append(cache[key])
        result = {}
        for k,rows in per.items():
            arr = np.stack([v[0] for v in rows])
            mse = sum(v[1] for v in rows)/sum(q.rgb.size for q in queries)
            result[k] = dict(total=arr.sum(0).tolist(),psnr_db=float(-10*np.log10(mse)),
                             correct10=arr[:,1].tolist(),code_hash=sha256(codes[k].tobytes()).hexdigest())
        output[clock] = result
        print(name,clock,{k:result[k]["total"][1]-result["keep"]["total"][1] for k in
              ("geometry","mlp_joint_11","attention_joint_11","coupled_joint_11","wide","veto_11",
               "coupled_consistent_11","coupled_allpixels_11") if k in result},flush=True)
    for method in codes:
        if output["arrival"][method]["correct10"][-1]!=output["final"][method]["correct10"][-1]:
            raise ValueError("same last map produced different depth")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    decisions = (OUT/"decisions.json").read_bytes()
    if sha256(decisions).hexdigest()!=LOCK or json.loads((OUT/"office.json").read_bytes())["decisions"]!=LOCK:
        raise ValueError("decision lock changed")
    d = json.loads(decisions)
    if list(MENU)!=d["menu"]:
        raise ValueError("action drift")
    backend = Tiled(args.device)
    out = dict(scope="Sealed persistent parameter edits under fixed centres and correspondence. No pose feedback.",
        device=args.device,decisions=LOCK,order=["near","correct","far","miss","correct5",
        "gain","harm","edge_net","object_net"],clips={})
    args.output.parent.mkdir(exist_ok=True,parents=True)
    for key in ("office",*FOLDS,"meeting"):
        start = time.perf_counter()
        out["clips"][key] = run(key,args.work,backend,d["clips"][key])
        print(key,"seconds",round(time.perf_counter()-start,2),flush=True)
    with args.output.open("x",encoding="utf8",newline="") as f:
        json.dump(out,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
