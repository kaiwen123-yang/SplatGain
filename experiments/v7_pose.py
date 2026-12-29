"""Geometric controls before learning. Report false camera motion when no pose was disturbed."""
import os
import sys
import json
import numpy as np
from experiments.v7_map import source,ROOT,run,emit,read
from experiments.v7_flow import load,PUBLIC
from experiments.v7_data import distort,location
from experiments.v7_causes import distances
from splatgain.v7_pose import graph,correct,trust


def scene(s):
    _,z,k,T,g=source(s,"direct")
    T=T[np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))]
    e=load(s,"sample")
    rows=[]
    for v in ("clean","mix4","camera"):
        U=T
        if v!="clean":
            q=json.loads((location(s,"direct",v)/"seal.json").read_text())
            U,_,_=distort(T,g,np.random.default_rng(q["seed"]),v)
        x,stats=graph(U,e)
        pred={"identity":x*0.,"graph":x,"trust":trust(x,stats),"tight":graph(U,e,.6)[0]}
        for a,d in pred.items():
            out=correct(U,d)
            rows.append(dict(scene=s,variant=v,arm=a,pairs=len(e),frames=len(T),moved=int((np.linalg.norm(d,axis=1)>.01).sum()),
                             **distances(T,out)))
    emit.save("pose_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        scene(sys.argv[1])
    else:
        from experiments.v5_summary import verify_group
        verify_group(ROOT,"flow",6)
        run("pose",{s:(set(),"v7_pose",[s],["results/pose_"+s+".csv"])for s in PUBLIC},6)
        emit.save("pose",[r for s in PUBLIC for r in read(ROOT/"results"/("pose_"+s+".csv"))])
