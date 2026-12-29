"""Supplement K packets with directly observed writing residuals, plus an independent relative-pose fit."""
import os
import sys
import json
import numpy as np
import cv2
import torch
from experiments.v7_map import ROOT,setup,run,sha,atomic,emit,read
from experiments.v7_aperture_data import ROOTS,TRAIN,VALID,perturb,DEST,source,sealed
from experiments.v7_aperture_packet import sensors,packet,SCENES
from experiments.v7_aperture_fit import stored,VERSIONS
from experiments.v7_windows import dump
from experiments.v7_flow import edges
from experiments.v5_summary import verify_group
from splatgain.v7_observed_pose import registration,relative_prior
from splatgain.v5_wire import decode

HERE=ROOT/"observed_packets"
STAGE="observed_packets"
OBJECTS=(*ROOTS,*SCENES)


@torch.inference_mode()
def build(s):
    if s not in OBJECTS:
        raise ValueError("training and legacy development sources only")
    setup()
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.057)
    folder=HERE/s
    folder.mkdir(exist_ok=True,parents=True)
    if s in ROOTS:
        c,z,k,T,_=source(s)
        g=torch.tensor(decode(sealed(s,"candidate.sgx").read_bytes()),device="cuda")
        d=torch.tensor(z.astype("f")/5000.,device=g.device)
        rgb=torch.tensor(c,device=g.device).contiguous()
        sample=stored(s,"rays")
        U,old,keep,move=perturb(s,T,g)
        inputs=[(T,g),(U,g),(U,old[keep])]
        ref=sha(DEST/s/"rays.pt")
    else:
        d,rgb,k,T,g,*_=sensors(s)
        c=rgb.cpu().numpy()
        z=(d*5000.).round().cpu().numpy().astype("<u2")
        sample=packet(s,"write")
        inputs=[(T,g)]
        move=d.new_zeros(len(d),6)
        ref=sha(ROOT/"registration_inputs"/s/"write.pt")
    px=sample["px"].cuda()
    values=sample["levels"].cuda()
    e=edges(c,z,k)
    stats=[]
    for name,(Q,field)in zip(VERSIONS,inputs):
        add=registration(field,k,Q,d,rgb,px,values)
        add["links"]=d.new_tensor(relative_prior(Q,e))
        record=dump(folder/(name+".pt"),add)
        # Targets are used only to audit after feature sealing.
        want=move if name!="real"else move*0.
        row=dict(scene=s,variant=name,split="fit"if s in TRAIN else "internal"if s in VALID else "legacy",
                 source=ref,observed=record,writes=len(d),sites=px.numel(),pairs=len(e))
        for key,err in (("before",want),("relative",want-add["links"][:,:6]),("direct",want-add["correction"])):
            row[key+"_mm"]=float(err[:,:3].norm(dim=-1).mean()*10.)
            row[key+"_mrad"]=float(err[:,3:].norm(dim=-1).mean()*5.)
        stats.append(row)
        print(s,name,row["relative_mm"],row["direct_mm"],flush=True)
    atomic(folder/"seal.json",stats)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        verify_group(ROOT,"registration_inputs",8)
        verify_group(ROOT,"aperture_data",24)
        tasks={s:(set(),"v7_observed_data",[s],[f"{STAGE}/{s}/seal.json"])for s in OBJECTS}
        run(STAGE,tasks,2)
        emit.save(STAGE,[q for s in OBJECTS for q in json.loads((HERE/s/"seal.json").read_text())])
