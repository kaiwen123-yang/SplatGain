"""History-sensitive S8 audit. Propagate estimated corrections; never reset to labels."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_joint import (inputs, readout, score, low, ROOMS, setup,
                                  write, Tiled, digest, links, error, make)
from experiments.s8_reassociate import freeze, apply_plan, load_plans

ARMS = ("standard","profile","sequential","branch","refresh","reset")


def system():
    import cv2
    from splatgain.stream import RGBDStream
    cv2.setRNGSeed(2407)
    return RGBDStream(stride=4,max_additions=3072)


def repeated(items,render,control,arm):
    """Feed the corrected camera into the next relative registration except for reset."""
    s = system()
    states = []
    for t,f in enumerate(items):
        if t%3==2:
            before = copy(s.mapper)
            ref = s.tracker.pose.copy()
        row = s.push(f)
        if not row["committed"]:
            raise ValueError("tracking failed")
        if t%3!=2:
            continue
        T0 = np.array(row["pose"])
        if arm=="standard":
            if s.mapper.fingerprint!=control[t,0,"standard"][2]:
                raise ValueError("unmatched original state")
            T = T0
            decision = 3
            base = control[t,0,"standard"][1]
        else:
            view = low(f,T0)
            track = links(items[t-1],f,ref)
            w,choices,h = make(before,view,low(items[t-1],ref),track,
                               np.arange(len(before.counts)),render,2)
            key = "branch" if arm in ("refresh","reset") else arm
            choice = choices[key]
            if arm=="refresh":
                s.mapper,T,_ = apply_plan(before,view,freeze(before,view),choice,True)
            else:
                s.mapper,T = w.write(choice)
            if arm!="reset":
                s.tracker.pose = T.copy()
            decision = choice.action
            base = h["frozen"]
            if t==2 and (base!=control[t,0,key][1] or
                         (arm!="refresh" and s.mapper.fingerprint!=control[t,0,key][2])):
                raise ValueError("first intervention does not match")
        states.append((copy(s.mapper),T.copy(),base,decision))
    return states


def single(items,control):
    """Only one intervention at a time. Recompute every later match and birth."""
    s = system()
    forks = []
    for t,f in enumerate(items):
        before = copy(s.mapper)
        row = s.push(f)
        if not row["committed"]:
            raise ValueError("lost original track")
        pose = np.array(row["pose"])
        for group in forks:
            for model,_,offset,_,_ in group.values():
                model.update(low(f,offset@pose))
        if t%3!=2:
            continue
        view = low(f,pose)
        frozen = freeze(before,view)
        sub = {}
        for arm in ARMS:
            key = "branch" if arm in ("refresh","reset") else arm
            choice,trial,refhash = control[t,0,key]
            m,T,_ = apply_plan(before,view,frozen,choice,arm=="refresh")
            if arm!="refresh" and m.fingerprint!=refhash:
                raise ValueError("changed first intervention")
            # Relative odometry is independent of the map. Use the corrected world anchor.
            offset = T@np.linalg.inv(pose) if arm not in ("reset","standard") else np.eye(4)
            sub[arm] = m,T,offset,trial,choice.action
        forks.append(sub)
    for group in forks:
        if group["standard"][0].fingerprint!=s.mapper.fingerprint:
            raise ValueError("subsequent standard branch diverged")
    return forks


def run(a,n):
    obs = inputs(a.work,n)
    plans = load_plans(a.source/f"joint_{n}.csv")
    if a.mode=="repeated":
        render = Tiled("cpu",blur_var=.09/16)
        runs = {}
        for arm in ARMS:
            runs[arm] = repeated(obs,render,plans,arm)
            print(n,arm,"sealed",flush=True)
    else:
        forks = single(obs,plans)
    seq,pose = readout(a.work,n,obs)
    backend = Tiled(a.device)
    scores = []
    for i,q in enumerate(seq.scoring()):
        t = i*3+2
        if sum(f.time<q.time for f in obs)!=t+1:
            raise ValueError("incorrect clock")
        target = pose(np.asarray(seq.maps[t]["T_wc"]))
        for clock in (("arrival","final") if a.mode=="repeated" else ("final",)):
            cache = {}
            for arm in ARMS:
                if a.mode=="repeated":
                    _,T,h,decision = runs[arm][i]
                    model = runs[arm][i if clock=="arrival" else -1][0]
                else:
                    model,T,_,h,decision = forks[i][arm]
                stamp = model.fingerprint
                if stamp not in cache:
                    cache[stamp] = score(model,pose(q.pose),q,backend)
                stats,good = cache[stamp]
                if arm=="standard":
                    original = good
                diff = good-original
                d,r = error(T,target)
                scores.append(dict(room=n,mode=a.mode,clock=clock,step=t,query=q.uid,arm=arm,
                                   action=decision,proposal=h,state=stamp,points=len(model.counts),
                                   to_given_mm=d,to_given_mrad=r,
                                   repair=int((diff>0).sum()),harm=int((diff<0).sum()),**stats))
    return scores


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--mode",choices=("single","repeated"),required=True)
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    setup()
    for name in a.rooms:
        out = a.folder/f"{a.mode}_{name}.csv"
        if out.exists():
            p.error("new receipt required")
        write(out,run(a,name))
        print(name,a.mode,flush=True)
