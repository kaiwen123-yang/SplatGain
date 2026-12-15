"""Audit sealed routing on sampled query rays. Never consumed by selection or training."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_targets import lift,room,FOLDS,MultiDepth,Tiled,digest,MENU,write,consensus
from experiments.s3_trace import sensor,query_pose

S5 = ROOT/"results/s5"
NAMES = ("sensor","consensus","reference")


def utility(project,groups,z,shared):
    base = project()["keep"]
    before = (abs(z-base)<=.10)
    v = np.zeros((48,7,4),int)
    for k in groups:
        rendered = project(k)
        if not np.array_equal(base,rendered["keep"]):
            raise ValueError("different keep")
        for i,action in enumerate(MENU[1:],1):
            delta = (abs(z-rendered[action])<=.10).astype(np.int8)-before
            v[k,i,:3] = delta[:,shared].sum(1)
            v[k,i,3] = delta[2,z[2]>0].sum()
    return v


def summarize(values,selection,fitted):
    a = values[...,3]
    out = {}
    for clock,u in (("arrival",a[:,0]),("final",a[:,1]),("mean",a.mean(1))):
        rows = {}
        for s,doc in selection.items():
            for i,e in enumerate(doc["events"]):
                action = np.array(list(map(int,e["actions"])))
                local = u[i,np.arange(48),action]
                regret = u[i].max(1)-local
                active = np.array(e["groups"]["full"])
                optimum = active[np.argsort(-regret[active],kind="stable")[:len(e["groups"]["mixed"])]]
                choices = fitted["events"][i]["choices"]
                proposed = [np.array(list(map(int,choices[f"{kind}_full_{s}"]))) for kind in ("attention","mlp")]
                for k,g in dict(e["groups"],oracle=optimum).items():
                    idx = np.asarray(g,int)
                    delta = [u[i,idx,p[idx]]-local[idx] for p in proposed]
                    stats = np.array([len(idx),np.count_nonzero(regret[idx]>0),regret[idx].sum(),
                        np.count_nonzero(local[idx]<0),np.maximum(-local[idx],0).sum(),
                        *[d.sum() for d in delta],np.sum(delta[0]>0),np.sum(delta[0]<0)],float)
                    rows[k] = rows.get(k,0)+stats
        out[clock] = {k:v.tolist() for k,v in rows.items()}
    for clock,i in (("arrival",0),("final",1)):
        p = np.concatenate([values[j,i,r["groups"]["full"],1:,:3].reshape(-1,3)
                            for j,r in enumerate(selection["11"]["events"])])
        out[clock+"_common_sign"] = {}
        for j in (0,1):
            signs = (np.sign(p[:,j])+1)*3+np.sign(p[:,2])+1
            out[clock+"_common_sign"][NAMES[j]] = np.bincount(signs,minlength=9).reshape(3,3).tolist()
    return out


def run(n,a,selection,fitted,renderer):
    rec,seq,frames,states = room(a.work,n)
    final = states[-1][0]
    totals = np.zeros((len(states),2,48,7,4),int)
    support = np.zeros(4,int)
    interventions = 0
    for i,(q,(uid,raw),(field,g)) in enumerate(zip(seq.scoring(),sensor(n,seq),states,strict=True)):
        if q.uid!=uid or sum(v.time<q.time for v in frames)!=3*i+3:
            raise ValueError("query mismatch")
        if any(v["events"][i]["cohort_hash"]!=digest(g) for v in selection.values()):
            raise ValueError("changed candidate")
        pose = query_pose(q,rec,seq)
        K = q.K.copy()
        K[:2,2] -= 1.
        K[:2] /= 4
        view = replace(q,pose=pose,K=K,rgb=q.rgb[1::4,1::4],depth=q.depth[1::4,1::4])
        pseudo,_ = consensus(frames,view)
        raw = raw[1::4,1::4]
        raw = np.where((raw>=.12)&(raw<=8.),raw,0.)
        z = np.stack((raw,pseudo,view.depth)).astype(float)
        common = np.all(z>0,0)
        support += np.array([(v>0).sum() for v in z]+[common.sum()])
        groups = np.unique(g[g>=0])
        axis = frames[3*i+2].pose[:3,:3]
        for j,(f,idx) in enumerate(((field,g),(final,lift(g,field,final)))):
            totals[i,j] = utility(renderer.prepare(f,idx,axis,view),groups,z,common)
            interventions += len(groups)
    np.save(a.folder/f"{n}.npy",totals,allow_pickle=False)
    print(n,interventions,flush=True)
    return dict(interventions=interventions,support=support.tolist(),hash=digest(totals),
                **summarize(totals,selection,fitted))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    source,fit = [(S5/(k+".json")).read_bytes() for k in ("select","fits")]
    if json.loads(fit)["selection"]!=sha256(source).hexdigest():
        raise ValueError("unsealed source")
    first,last = [json.loads(v)["clips"] for v in (source,fit)]
    renderer = MultiDepth(Tiled("cuda",blur_var=.09/16))
    clips = {n:run(n,a,first[n],last[n],renderer) for n in FOLDS}
    write(a.output,dict(fits=sha256(fit).hexdigest(),support=[*NAMES,"common"],
          order=["groups","regret_positive","regret","harmful","loss","attention_net","mlp_net",
                 "attention_better","attention_worse"],clips=clips))
