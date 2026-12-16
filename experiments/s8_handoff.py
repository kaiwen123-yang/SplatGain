"""Do map-fit pose increments transfer to an older, untouched RGB-D view?

The validator uses the first sensor packet of the three-frame window, outside
the fitted pair. No output observation, query pose or mask is used for decisions.
"""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_joint import (inputs, readout, score, low, ROOMS, setup,
                                  write, Tiled, links, error, make, camera, stress)
from experiments.s8_horizon import system
from experiments.s8_reassociate import load_plans


def project(image,xy):
    x,y = np.floor(xy).astype(np.int64).T
    u,v = (xy-np.column_stack((x,y))).T
    if image.ndim==3:
        u,v = u[:,None],v[:,None]
    return (((1-u)*image[y,x]+u*image[y,x+1])*(1-v)
            + ((1-u)*image[y+1,x]+u*image[y+1,x+1])*v)


def check(a,Ta,b,initial,proposed):
    """Compare two cameras on exactly the same source points, valid in both views."""
    y,x = np.mgrid[2:a.depth.shape[0]-2:8,2:a.depth.shape[1]-2:8]
    z = a.depth[y,x]
    valid = (z>=.12)&(z<=8.)
    y,x,z = y[valid],x[valid],z[valid]
    world = (np.column_stack((x,y,np.ones(len(z)))) @ np.linalg.inv(a.K).T*z[:,None])@Ta[:3,:3].T+Ta[:3,3]
    mask = np.ones(len(z),bool)
    errors = []
    for T in (initial,proposed):
        p = ((world-T[:3,3])@T[:3,:3])@b.K.T
        xy = p[:,:2]/np.maximum(.12,p[:,2:])
        upper = np.array(b.depth.shape[::-1])-2
        mask &= ((xy>=1)&(xy<=upper)).all(1)&(p[:,2]>=.12)
        xy = np.clip(xy,1,upper)
        i,j = np.floor(xy).astype(int).T
        corners = b.depth[j[:,None]+[0,0,1,1],i[:,None]+[0,1,0,1]]
        mask &= (corners.min(1)>=.12)&(corners.max(1)<=8.)&(np.ptp(corners,axis=1)<.05)
        dz = abs(project(b.depth,xy)-p[:,2])
        dc = abs(project(b.rgb,xy)-a.rgb[y,x]).mean(1)
        errors.append(np.column_stack((np.minimum(dz,.05),np.minimum(dc,.15))))
    if mask.sum()<100:
        return dict(pairs=int(mask.sum()),depth_gain=0.,color_gain=0.,accept=0)
    gain = (errors[0][mask]-errors[1][mask]).mean(0)
    return dict(pairs=int(mask.sum()),depth_gain=float(gain[0]),color_gain=float(gain[1]),
                accept=int((gain>0).all()))


def run(a,n):
    obs = inputs(a.work,n)
    locks = load_plans(a.source/f"joint_{n}.csv")
    rows = []
    tracker = system()
    for t,f in enumerate(obs):
        row = tracker.push(f)
        if not row["committed"]:
            raise ValueError("lost baseline")
        T = np.asarray(row["pose"])
        if t%3==0:
            first = T
        if t%3!=2:
            continue
        for code in range(8):
            delta,_,_ = stress(code,t+100*ROOMS.index(n))
            ref = camera(T,delta)
            for arm in ("branch","profile","pose","sequential"):
                choice,lock,_ = locks[t,code,arm]
                target = camera(ref,choice.x)
                verdict = check(obs[t-2],first,f,ref,target)
                rows.append(dict(room=n,step=t,case=code,arm=arm,proposal=lock,**verdict))
    write(a.folder/f"handoff_{n}.csv",rows)
    render = Tiled("cpu",blur_var=.09/16)
    states = {}
    for arm in ("handoff","veto"):
        s = system()
        series = states[arm] = []
        for t,f in enumerate(obs):
            ref = s.tracker.pose.copy()
            before = copy(s.mapper)
            row = s.push(f)
            if not row["committed"]:
                raise ValueError("lost policy")
            T = np.asarray(row["pose"])
            if t%3==0:
                first = T
            if t%3!=2:
                continue
            w, choices, h = make(before,low(f,T),low(obs[t-1],ref),links(obs[t-1],f,ref),
                                np.arange(len(before.counts)),render,2)
            m,fit = w.write(choices["branch"])
            decision = check(obs[t-2],first,f,T,fit)
            if decision["accept"]:
                s.tracker.pose = fit
            if arm=="handoff" or decision["accept"]:
                s.mapper = m
            series.append((copy(s.mapper),s.tracker.pose.copy(),h["frozen"],decision))
        print(n,arm,"sealed",flush=True)
    seq,pose = readout(a.work,n,obs)
    backend = Tiled(a.device)
    rows = []
    for i,q in enumerate(seq.scoring()):
        t = 3*i+2
        if sum(f.time<q.time for f in obs)!=t+1:
            raise ValueError("clock drift")
        for arm,series in states.items():
            for clock,j in (("arrival",i),("final",-1)):
                _,T,lock,info = series[i]
                model = series[j][0]
                stats,_ = score(model,pose(q.pose),q,backend)
                dist,angle = error(T,pose(np.asarray(seq.maps[t]["T_wc"])))
                rows.append(dict(room=n,arm=arm,clock=clock,query=q.uid,step=t,proposal=lock,
                                 to_given_mm=dist,to_given_mrad=angle,points=len(model.counts),
                                 state=model.fingerprint,**info,**stats))
    write(a.folder/f"transfer_{n}.csv",rows)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    setup()
    for name in a.rooms:
        if any((a.folder/f"{part}_{name}.csv").exists() for part in ("transfer","handoff")):
            p.error("new receipts required")
        run(a,name)
