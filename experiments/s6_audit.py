"""Outer-fold conditional gains on common sampled sensor, consensus and reference rays."""
from argparse import ArgumentParser
from pathlib import Path
from dataclasses import replace
import sys
import json
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_calls import (S6,FOLDS,SEEDS,episode,maps_for,protect,inputs,lift,apply,
                                  room,MultiDepth,Tiled,consensus,MENU,save_json,digest)
from experiments.s3_trace import sensor,query_pose
from experiments.s5_select import S5


def measure(a,n):
    d,e = [json.loads((S6/(k+".json")).read_bytes())["clips"][n] for k in ("decisions","extra")]
    experts = {v["key"]:v for v in json.loads((S6/"experts.json").read_bytes())["fits"]}
    inner = {v["tag"]:v for v in json.loads((S5/"oof.json").read_bytes())["episodes"]}
    locks = json.loads((S6/"calls.json").read_bytes())["episodes"]
    rec,seq,frames,batches = room(a.work,n)
    obs,_ = inputs(a,n)
    final = batches[-1][0]
    renderer = MultiDepth(Tiled("cuda",blur_var=.09/16))
    views = []
    for i,(q,(uid,raw)) in enumerate(zip(seq.scoring(),sensor(n,seq),strict=True)):
        if q.uid!=uid or sum(f.time<q.time for f in frames)!=3*i+3:
            raise ValueError("bad query")
        k = q.K.copy()
        k[:2,2] -= 1
        k[:2] /= 4
        view = replace(q,pose=query_pose(q,rec,seq),K=k,depth=q.depth[1::4,1::4],rgb=q.rgb[1::4,1::4])
        z,_ = consensus(frames,view)
        r = raw[1::4,1::4]
        stack = np.stack([np.where((r>=.12)&(r<=8.),r,0),z,view.depth]).astype(float)
        views.append((view,stack))
    result = {}
    for s in SEEDS:
        key,p = episode(n,"meeting",s,a,obs,experts,inner)
        states,terminal,axis = maps_for(batches,frames,p[0],obs["r"])
        # The meeting outer split trained these exact proposals without this target.
        # Only the gate for n (not the meeting gate) is tested here.
        with np.load(a.calls/(key+".npz"),allow_pickle=False) as f:
            if digest(f["changes"],f["swaps"],f["actions"])!=locks[key]["hash"]:
                raise ValueError("conditional labels drift")
            np.testing.assert_array_equal(p,f["actions"])
            proxy = f["changes"]
        forecast = np.load(a.forecasts/f"{n}_{s}.npy",allow_pickle=False)
        if digest(forecast)!=d[str(s)]["hash"]:
            raise ValueError("forecast mismatch")
        predicted = forecast[...,0]-forecast[...,1]
        values = np.zeros((len(batches),48,2,2,4),np.int32)
        changed = np.zeros(values.shape[:-1],bool)
        support = np.zeros(2,int)
        for i,(field,reg) in enumerate(batches):
            view,z = views[i]
            common = np.all(z>0,0)
            support += [int(common.sum()),int((z[2]>0).sum())]
            for clock in range(2):
                late = clock and i+1<len(batches)
                codes = np.stack([protect(v[i],obs["r"][i],late) for v in p])
                if not late:
                    for m,k in enumerate(("local","fixed","fixed_mlp")):
                        log = (d if not m else e)[str(s)]["events"][i]
                        if not m:
                            np.testing.assert_array_equal(codes[0],list(map(int,log["proposals"][k])))
                        else:
                            ids = log["sites"]["fixed"]
                            np.testing.assert_array_equal(codes[m,ids],np.array(list(map(int,log["proposals"][k])))[ids])
                diff = codes[1:]!=codes[0]
                changed[i,:,:,clock] = diff.T
                if not diff.any():
                    continue
                if clock:
                    g = lift(reg,field,final)
                    f = apply(final,np.where(g>=0,0,terminal),axis)
                else:
                    g,f = reg,states[i]
                render = renderer.prepare(f,g,frames[3*i+2].pose[:3,:3],view)
                old = render(background=codes[0])["keep"]
                correct = abs(z-old)<=.10
                for k in np.flatnonzero(diff.any(0)):
                    images = render(k,background=codes[0])
                    np.testing.assert_array_equal(images[MENU[codes[0,k]]],old)
                    for m in np.flatnonzero(diff[:,k]):
                        new = images[MENU[codes[m+1,k]]]
                        delta = (abs(z-new)<=.10).astype(int)-correct
                        values[i,k,m,clock,:3] = delta[:,common].sum(1)
                        values[i,k,m,clock,3] = delta[2,z[2]>0].sum()
        rows = {}
        for tag in ("joint","no_price","discount","fixed","fixed_random","fixed_regret",
                    "fixed_conflict","full"):
            mask = np.zeros((len(batches),48),bool)
            for j,event in enumerate(e[str(s)]["events"]):
                mask[j,event["sites"][tag]] = True
            u = values[mask]
            take = mask[:-1]
            v = predicted[:-1][take]
            truth = proxy[take][...,1]
            rows[tag] = dict(selected=int(mask.sum()),changed=changed[mask].sum(0).tolist(),
                reference=u[...,3].sum(0).tolist(),benefit=(u[...,3]>0).sum(0).tolist(),
                loss=(u[...,3]<0).sum(0).tolist(),sensor_target=truth.sum(0).tolist(),
                predicted=v.sum(0).tolist(),abs_error=np.abs(v-truth).sum(0).tolist(),
                zero_error=np.abs(truth).sum(0).tolist())
        common_sign = {}
        active = (obs["c"]>0)
        for m in range(2):
            for j in range(2):
                v = values[:,:,m,j][active]
                common_sign[f"{m}_{j}"] = {
                    k:np.bincount(3*(np.sign(v[:,t])+1)+np.sign(v[:,2])+1,minlength=9).reshape(3,3).tolist()
                    for t,k in enumerate(("sensor","consensus"))}
        np.savez(a.folder/f"{n}_{s}.npz",values=values,changed=changed)
        result[s] = dict(positions=rows,sign=common_sign,support=support.tolist(),hash=digest(values,changed))
        print(n,s,flush=True)
    return n,result


def run(job):
    return measure(*job)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("inputs","probe","oof","calls","forecasts","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(2) as pool:
        clips = dict(pool.map(run,[(a,n) for n in FOLDS]))
    save_json(a.output,dict(clips=clips,modes=["attention","mlp"],clocks=["arrival","final"],
         source={k:sha256((S6/(k+".json")).read_bytes()).hexdigest() for k in ("calls","decisions","extra")}))
