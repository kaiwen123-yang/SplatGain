"""Full-resolution, offline sensor/scan and fixed-action decompositions. No fitting."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_replay import OUT,plans,room,FOLDS,Tiled,query_pose,apply,_states,_edges
from splatgain.real import bonn,vista

KEYS = ("geometry_aligned","wide",*(f"{k}_aligned_{s}" for k in ("coupled","mlp") for s in (11,29,47)))
ORDER = ("valid","gain","harm","net","near","far","miss","net5","edge_net",
         "near_to_good","miss_to_good","good_to_near","good_to_miss")


def sensor(name,seq):
    if name=="bonn":
        import cv2
        root = seq.root/"static_close_far"
        gt = np.loadtxt(root/"groundtruth.txt")
        times,files = bonn._images(root,"depth")
        rays = bonn._depth_rays()
    for q in seq.queries:
        if name=="bonn":
            j = int(np.argmin(abs(times-q["timestamp"])))
            if abs(times[j]-q["timestamp"])>.02:
                raise ValueError("time offset too large")
            z = cv2.imread(str(root/files[j]),cv2.IMREAD_UNCHANGED)
            if z.dtype!=np.uint16 or z.shape!=rays.shape[:2]:
                raise ValueError("bad depth")
            raw = bonn.align_depth(z,rays,bonn.camera_pose(gt,times[j]),np.asarray(q["T_wc"]))
        else:
            stamp = q["wallclock_iso"].replace(":","_")
            raw = vista.read_sample(seq.root,"data/"+vista.FIELDS["depth"]+"/"+stamp+".png","depth")
            raw = raw.astype(np.float32)/1000.
        yield str(q["id"]),raw


def stats(a,b,t,ok,edge):
    i,j = a[ok],b[ok]
    d = (j==1).astype(np.int8)-(i==1)
    mat = np.bincount(4*i+j,minlength=16).reshape(4,4)
    v = mat.sum(0)-mat.sum(1)
    return np.array([len(d),(d>0).sum(),(d<0).sum(),v[1],v[0],v[2],v[3],
                     t[ok].sum(),d[edge[ok]].sum(),mat[0,1],mat[3,1],mat[1,0],mat[1,3]])


def audit(old,new,raw,reference,paired=True):
    if raw.shape!=reference.shape or old.shape!=raw.shape or new.shape!=old.shape:
        raise ValueError("unpaired images")
    results,change = {},[]
    r = (raw>=.12)&(raw<=8)
    s = reference>0
    for name,z,mask,other in (("scan",reference,s,r),("sensor",raw,r,s)):
        ref = z.astype(float)
        edge = _edges(ref,mask,.1)&mask
        a,b = (_states(d,ref,.1) for d in (old,new))
        t = (_states(new,ref,.05)==1).astype(np.int8)-(_states(old,ref,.05)==1)
        results[name] = stats(a,b,t,mask,edge)
        if not paired:
            return results
        results[name+"_common"] = stats(a,b,t,mask&other,edge)
        results[name+"_only"] = results[name]-results[name+"_common"]
        change.append((b==1).astype(int)-(a==1))
    gap = raw.astype(float)-reference
    sign = 3*(change[1]+1)+change[0]+1
    for k,zone in (("closer",gap<-.1),("similar",abs(gap)<=.1),("farther",gap>.1)):
        results[k] = np.bincount(sign[r&s&zone],minlength=9).reshape(3,3)
    return results


def subsets(code,cut):
    return {k:np.where(mask,code,0) for k,mask in (
        ("first",np.arange(len(code))<cut),("later",np.arange(len(code))>=cut),
        ("expand",code==6),("others",code!=6))}


def run(name,work,backend,record,check):
    rec,seq,frames,prefix = room(work,name)
    if rec["manifest"]!=record["manifest"]:
        raise ValueError("different sequence")
    axes,all_codes,_ = plans(prefix,frames,record["events"])
    codes = {k:all_codes[k] for k in ("keep",*KEYS)}
    for key in KEYS:
        if key.startswith("coupled"):
            for part,code in subsets(codes[key],len(prefix[0][1])).items():
                codes[key+"_"+part] = code
    totals = {k:defaultdict(int) for k in codes if k!="keep"}
    per = defaultdict(list)
    for i,(q,(uid,raw)) in enumerate(zip(seq.scoring(),sensor(name,seq),strict=True)):
        if q.uid!=uid or sum(f.time<q.time for f in frames)!=3*i+3:
            raise ValueError("query drift")
        field = prefix[i][0]
        n = len(field["ids"])
        pose = query_pose(q,rec,seq)
        for k,c in codes.items():
            im = backend(apply(field,c[:n],axes[:n]),q.K,pose,q.size)[0]
            z = np.where(im[...,5]==0,np.inf,im[...,5])
            if k=="keep":
                old = z
                continue
            row = audit(old,z,raw,q.depth,k in KEYS)
            for scope,v in row.items():
                totals[k][scope] += v
            per[k].append(int(row["scan"][3]))
            if k in KEYS and per[k][-1]!=check[k]["correct10"][i]-check["keep"]["correct10"][i]:
                raise ValueError("different S2 outcome")
        print(name,uid,per["coupled_aligned_11"][-1],flush=True)
    return {k:dict(per=per[k],edited=int(np.count_nonzero(codes[k])),
                   **{scope:v.tolist() for scope,v in values.items()}) for k,values in totals.items()}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    raw = (OUT/"factorial.json").read_bytes()
    records = json.loads(raw)["clips"]
    check = json.loads((OUT/"factorial_scores.json").read_bytes())["clips"]
    backend = Tiled("cuda")
    data = {k:run(k,a.work,backend,records[k],check[k]["arrival"]) for k in FOLDS}
    with a.output.open("x",encoding="utf8",newline="") as stream:
        json.dump(dict(source=sha256(raw).hexdigest(),order=ORDER,clips=data),stream,
                  allow_nan=False,separators=(",",":"))
        stream.write("\n")
