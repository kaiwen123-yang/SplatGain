"""When a move is only partly allowed, withdraw and deposit on the same physical slot at one fraction."""
import sys
import os
import json
from unittest.mock import patch
import numpy as np
from experiments import v7_loss_cross as paired
from experiments.v7_map import ROOT,Seal,sha,MODES,run,read,emit
from experiments.v5_summary import verify_group
from experiments.v7_spread_protect import endpoint
from experiments.v7_pair_shift_check import LOOKUP,ARMS,STAGE,SCENES
from splatgain.v7_barrier import replace_opacity,basis
from splatgain.v7_lock import opacity
from splatgain.v5_wire import decode


def align(x,y,v,changed,offset=0):
    src=np.flatnonzero(changed)
    target=np.arange(len(src))+len(changed)
    assert not x[target].any()and not y[src].any()
    old=x[src].astype(np.int64);moved=y[target].astype(np.int64)
    remove=old-v[src].astype(np.int64)
    add=v[target].astype(np.int64)
    assert (remove>=0).all()and (add<=moved).all()
    floor=np.maximum(1,old)
    capacity=np.maximum(1,moved)
    a=np.minimum(remove,np.where(moved>0,old*add//capacity,remove))
    bound=np.where(old>0,moved*remove//floor,add)
    result=v.copy()
    result[src]=old-a
    result[target]=np.minimum(add,np.roll(bound,offset))
    assert ((result>=np.minimum(x,v))&(result<=np.maximum(x,v))).all()
    return result


def fields(s,m):
    folder=ROOT/"spread_protect"/m/"maps"/s
    logs={q["arm"]:q for q in json.loads((folder/"sealed.json").read_text())}
    def item(k):
        p=folder/(k+".sgx")
        assert sha(p)==logs[k]["field"]
        return p.read_bytes()
    a=decode(endpoint(s,m,"joint_empty"))
    b=decode(endpoint(s,m,"guard"))
    template,x,y,moved=basis(a,b)
    assert replace_opacity(template,x)==item("base")and replace_opacity(template,y)==item("full")
    envelope=opacity(item("coverage"))
    protected=opacity(item("ten"))
    c=align(x,y,envelope,moved)
    d=align(x,y,protected,moved)
    # Control A changes only the paired deposits. Control B holds unmatched births off as well.
    split=len(moved)+int(moved.sum())
    novel=c.copy()
    novel[split:]=0
    single=envelope.copy()
    single[len(moved):split]=c[len(moved):split]
    partial=c.copy()
    partial[len(moved):split]=((c[len(moved):split].astype(int)+envelope[len(moved):split])//2).astype("u1")
    masks=dict(pair=c,ten_pair=d,old_only=novel,deposit_only=single,half=partial,
               rotate=align(x,y,envelope,moved,191))
    return {key:replace_opacity(template,value)for key,value in masks.items()},x,y


def build(s,m):
    items,x,y=fields(s,m)
    target=Seal(STAGE,s,m)
    rows=[]
    for a,v in items.items():
        target.put(a,v)
        value=opacity(v)
        delta=value.astype(int)-x
        rows.append(dict(scene=s,mode=m,arm=a,volume=int(np.abs(delta).sum()),changed=int((delta!=0).sum()),
             increase=int(delta.clip(0,None).sum()),decrease=int((-delta).clip(0,None).sum())))
    target.finish(ARMS)
    emit.save(f"{STAGE}_actions_{m}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        op,s,m=sys.argv[1:]
        assert s in SCENES and m in MODES and op in ("build","score")
        if op=="build":
            build(s,m)
        else:
            with patch.multiple(paired,INPUTS=LOOKUP,STAGE=STAGE):
                paired.process(s,m)
    else:
        verify_group(ROOT,"spread_protect",12)
        tasks={"map_"+m+"_"+s:(set(),"v7_pair_shift",["build",s,m],
            [f"{STAGE}/{m}/maps/{s}/sealed.json",f"results/{STAGE}_actions_{m}_{s}.csv"])
            for m in MODES for s in SCENES}
        maps=set(tasks)
        for s in SCENES:
            for m in MODES:
                tasks["read_"+m+"_"+s]=(maps,"v7_pair_shift",["score",s,m],[f"results/{STAGE}_{m}_{s}.csv"])
        run(STAGE,tasks,3)
        for ext in ("","_actions"):
            key=STAGE+ext
            emit.save(key,[r for m in MODES for s in SCENES for r in read(ROOT/f"results/{key}_{m}_{s}.csv")])
