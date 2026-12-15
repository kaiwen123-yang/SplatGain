"""Use common-truth intervals on future map frames. Query diagnostics run separately."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import FOLDS,room,Tiled,Measurement,support,statistics,digest,MENU
from experiments.s2_inputs import write
from splatgain.birth import witnesses,COUNT
from splatgain.multidepth import MultiDepth
from splatgain.interval import effects,axial


def label(view,anchor,weights,d):
    y,x,owner = witnesses(view,anchor)
    z = view.depth[y,x].astype(float)
    w = weights[y,x].astype(float)
    old = d["keep"][y,x]
    def reduce(v):
        return np.bincount(owner,weights=v,minlength=COUNT)
    out = []
    for k in MENU[1:]:
        win,loss = effects(old,d[k][y,x],z,axial(z))
        out.append(np.column_stack([reduce(a) for a in (win,loss,w*win,w*loss)]))
    return np.stack(out,1)


def make(name,a,backend):
    rec,_,frames,prefix = room(a.work,name)
    with np.load(a.proxy/(name+".npz"),allow_pickle=False) as f:
        data = dict(f)
    if str(data["manifest"])!=rec["manifest"] or data["identities"].tolist()!=[digest(r) for _,r in prefix]:
        raise ValueError("changed cohorts")
    sample = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    rows = []
    for i,(field,region) in enumerate(prefix[:-1]):
        j = 3*i+2
        anchor = frames[j]
        pair = []
        for h,t in enumerate((j+1,j+3)):
            view = frames[t]
            w = support(sample[t],sample[t-3:t])[...,-1]
            d = backend(field,region,anchor.pose[:3,:3],view)
            old = statistics(view,anchor,w,d)[1][...,:4]
            np.testing.assert_array_equal(old.astype(np.float32),data["targets"][i,:,h])
            pair.append(label(view,anchor,w,d))
        rows.append(np.stack(pair,1))
    original = data["targets"]
    new = data["targets"] = np.array(rows,np.float32)
    np.savez(a.folder/(name+".npz"),**data)
    result = dict(old=digest(original),new=digest(new))
    for title,k in [("raw",0),("joint",2)]:
        p,q = (arr[...,k].astype(float)-arr[...,k+1] for arr in (original,new))
        result[title] = dict(hard=p.sum((0,1,2)).tolist(),uniform=q.sum((0,1,2)).tolist(),
                             active=int(np.count_nonzero((p!=0)|(q!=0))),
                             opposite=int(np.count_nonzero(p*q<0)))
    print(name,round(result["raw"]["uniform"][-1]),flush=True)
    return result


def paired(name,work,backend,record,trace):
    from experiments.s3_trace import plans,sensor,query_pose,apply,_states
    rec,seq,frames,prefix = room(work,name)
    if rec["manifest"]!=record["manifest"]:
        raise ValueError("different manifest")
    axes,codes,_ = plans(prefix,frames,record["events"])
    keys = ["wide","geometry_aligned",*(f"{k}_aligned_{s}" for k in ("coupled","mlp") for s in (11,29,47))]
    rows = {k:[] for k in keys}
    for i,(q,(uid,raw)) in enumerate(zip(seq.scoring(),sensor(name,seq),strict=True)):
        if q.uid!=uid or sum(f.time<q.time for f in frames)!=3*i+3:
            raise ValueError("query drift")
        field = prefix[i][0]
        n = len(field["ids"])
        pose = query_pose(q,rec,seq)
        mask = (q.depth>0)&(raw>=.12)&(raw<=8)
        r,s = raw[mask].astype(float),q.depth[mask].astype(float)
        radius = axial(r)
        inside = abs(r-s)<=radius
        for key in ("keep",*keys):
            im = backend(apply(field,codes[key][:n],axes[:n]),q.K,pose,q.size)[0]
            z = im[...,5][mask]
            z[z==0] = np.inf
            if key=="keep":
                old = z
                continue
            def diff(t):
                return (_states(z,t,.1)==1).astype(int)-(_states(old,t,.1)==1)
            h,ref = diff(r),diff(s)
            g,b = effects(old,z,r,radius)
            smooth = g-b
            rows[key].append([len(r),int(inside.sum()),int(h.sum()),float(smooth.sum()),int(ref.sum()),
                int(np.abs(h-ref).sum()),float(np.abs(smooth-ref).sum()),
                int((ref-h)[inside].sum()),int((ref-h)[~inside].sum()),
                int(np.abs((ref-h)[inside]).sum()),int(np.abs((ref-h)[~inside]).sum())])
    for key,values in rows.items():
        v = np.sum(values,0)
        if v[2]!=trace[key]["sensor_common"][3] or v[4]!=trace[key]["scan_common"][3]:
            raise ValueError("raw or scan support mismatch")
    print(name,"paired",flush=True)
    return {k:np.sum(v,0).tolist() for k,v in rows.items()}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["map","audit"])
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--proxy",type=Path)
    p.add_argument("--folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    if a.mode=="map":
        if a.folder is None or a.proxy is None:
            p.error("specify --folder and --proxy")
        a.folder.mkdir(exist_ok=False,parents=True)
        render = MultiDepth(Tiled("cuda",blur_var=.09/16))
        write(a.output,dict(menu=MENU[1:],clips={n:make(n,a,render) for n in FOLDS}))
    else:
        old = json.loads((ROOT/"results/s2/factorial.json").read_bytes())["clips"]
        t = json.loads((ROOT/"results/s3/trace.json").read_bytes())["clips"]
        full = Tiled("cuda")
        order = ["common","inside","sensor","uniform","reference","hard_l1","uniform_l1",
                 "gap_in","gap_out","l1_in","l1_out"]
        write(a.output,dict(order=order,clips={n:paired(n,a.work,full,old[n],t[n]) for n in FOLDS}))
