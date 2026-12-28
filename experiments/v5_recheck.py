"""Frozen post-training test of alternate-camera validation and a stronger starting field."""
import sys
import os
import json
import numpy as np
import torch
from pathlib import Path
from unittest.mock import patch
from experiments.v5_data import DEV,PRIVATE,BANK,ROOT,OLD,atomic,sha,run
from experiments import v5_packets as data,v5_second as fitted,v5_delivery as deliver,v5_score as evalmaps
from experiments.v4_sources import preload,read
from experiments.v4_controls import save
from experiments.v5_fit import SEEDS,restore
from splatgain.v5_wire import encode
from splatgain.v3x_compact import unpack
from splatgain.v5_accept import difference,alternatives,rollback

EXTENSIONS=("credit","plain","pool","own","offset","unfiltered","retain","fixed","mute")
TRIALS=tuple(f"{k}_11"for k in EXTENSIONS)+tuple(f"{k}_{i}"for i in (29,47)for k in ("credit","plain","pool"))
NAMES=("direct","prior")


def reference(s,mode):
    if mode=="direct":
        return BANK/s/"seed.sg16"
    folder=OLD/"guarded"/(s[-1]if s in PRIVATE else s)
    q=json.loads((folder/"guard.json").read_text())
    path=folder/"guard/field.sg16"
    rec=json.loads((BANK/s/"mapper.json").read_text())
    assert sha(path)==q["map_id"] and sha(path.parent/"poses.f32")==q["pose_sha"]
    assert rec["sensor"]==q["sensor"] and rec["camera_csv"]==q["camera"]
    return path


@torch.inference_mode()
def build(s,mode):
    preload()
    d=ROOT/mode/"maps"/s
    d.mkdir(parents=True,exist_ok=True)
    c,z,k,T,g=data.inputs(BANK/s)
    origin=reference(s,mode)
    if mode=="direct":
        b=fitted.attach(s)
    else:
        from experiments.v5_witness import observe
        g=unpack(origin.read_bytes())
        T=np.fromfile(origin.parent/"poses.f32","<f4").reshape(-1,4,4).astype("d")
        b={k:v.cuda()for k,v in data.build(c,z,k,T,g).items()}
        b["witness"]=observe(b,c,z,k,T).cuda()
    original=b["field"]
    publish=[]
    for i in SEEDS:
        for family in ("joint","plain","pool"):
            net,w=restore(family,i)
            switches=("on","fixed","mute") if i==11 and family=="joint" else ("on",)
            for flag in switches:
                f,twist,_,logits=deliver.predict(b,net,flag)
                measured=unpack20(f)
                check=alternative_masks(b,measured,c,z,k,T)
                gate,own=check
                primary=family if family!="joint" else ("credit" if flag=="on" else flag)
                masks={primary:gate}
                if flag=="on" and i==11 and family=="joint":
                    no_old=gate.clone()
                    no_old[:,:,0]=False
                    masks.update(own=own,offset=gate.roll(1,1),retain=no_old,
                                 unfiltered=torch.ones_like(gate))
                for key,mask in masks.items():
                    name=f"{key}_{i}"
                    edit,allowed=rollback(b,f,mask)
                    # Skip only exact optical zeroes in the wire representation.
                    n=len(original)
                    kept=edit[n:,10]*255>.5
                    selected=torch.cat([edit[:n],edit[n:][kept]],0)
                    file=d/(name+".sgx")
                    file.write_bytes(encode(selected.cpu().numpy()))
                    if mode=="direct" and key=="unfiltered":
                        ref=ROOT/"competitive/maps"/s/"joint_11.sgx"
                        # Atomic GPU reductions can change low bits; log the identity.
                        print("repeat",s,sha(file)==sha(ref))
                    publish.append(dict(scene=s,arm=name,model=w,source=sha(origin),field=sha(file),
                                    points=len(selected),size=file.stat().st_size,old_groups=allowed,
                                    new_active=int(kept.sum()),offered=len(f)-n))
            del net
    order={q["arm"]:q for q in publish}
    assert len(order)==len(publish)==len(TRIALS)
    atomic(d/"sealed.json",[order[a] for a in TRIALS])
    print(s,mode,len(order))


def unpack20(g):
    from splatgain.v5_wire import decode
    return torch.as_tensor(decode(encode(g.cpu().numpy())),device=g.device)


def alternative_masks(b,g,c,z,k,T):
    reward,V,K=difference(b["field"],g,c,z,k,T)
    return alternatives(b,reward,V,K)[:2]


def score(s,mode):
    from experiments import v4_controls
    dest=ROOT/mode
    d=dest/"inputs"/s
    d.mkdir(parents=True,exist_ok=True)
    file=reference(s,mode)
    p=d/"seed.sg16"
    if not p.exists():
        p.symlink_to(file)
    assert p.samefile(file)
    atomic(d/"seal.json",dict(files={"seed.sg16":sha(p)}))
    (dest/"results").mkdir(exist_ok=True)
    with patch.multiple(evalmaps,MAPS=dest/"maps",BANK=dest/"inputs",ARMS=TRIALS,ALL=("compact",*TRIALS)),patch.object(v4_controls,"ROOT",dest):
        evalmaps.score(s)


def queue():
    tasks={}
    for mode in NAMES:
        for s in DEV:
            tasks["build_"+mode+"_"+s]=(set(),"v5_recheck",["build",s,mode],
                   [f"{mode}/maps/{s}/sealed.json"])
    upstream=set(tasks)
    for mode in NAMES:
        for s in DEV:
            tasks["read_"+mode+"_"+s]=(upstream,"v5_recheck",["score",s,mode],
                     [f"{mode}/results/panel_{s}.csv"])
    run("counter",tasks,6)


if __name__=="__main__":
    torch.set_num_threads(1)
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        with fitted.setup():
            if sys.argv[1]=="build":
                torch.cuda.set_per_process_memory_fraction(.15)
                build(sys.argv[2],sys.argv[3])
            else:
                score(sys.argv[2],sys.argv[3])
