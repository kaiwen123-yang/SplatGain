"""Pure RGB depth proposals at missing and disputed locations. Only the training subset is diagnosed."""
import os
import sys
import time
import json
import numpy as np
import cv2
import torch
from experiments.v7_map import ROOT,setup,emit,run,read,sha,atomic
from experiments.v7_scanbank import data,HERE,STORE,source,sealed,evidence
from experiments.v7_windows import clearances,references
from experiments.v5_summary import verify_group
from splatgain.v7_stereo import infer,tests

DEST=HERE/"stereo"


@torch.inference_mode()
def propose(s):
    assert s in data.TRAIN
    setup()
    torch.cuda.set_per_process_memory_fraction(.115)
    c,z,k,T,_=source(s)
    rgb=torch.tensor(c,device="cuda").contiguous()
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    obs,_=evidence(s)
    folder=DEST/s
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"rgb.pt"
    torch.cuda.synchronize()
    start=time.monotonic()
    ids,rec=infer(rgb,depth,k,T,obs)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    assert torch.isfinite(rec).all()and len(ids)==len(ids.unique())
    torch.save((ids.cpu(),rec.cpu()),path)
    row=dict(scene=s,file=sha(path),source=sha(sealed(s,"evidence.pt")),selected=len(ids),
             seconds=elapsed,**{a:int(b.sum())for a,b in tests(rec).items()})
    atomic(folder/"seal.json",row)
    print(s,len(ids),row["mutual"],row["unsupported"],round(elapsed,4))


def predictions(s):
    path=DEST/s/"rgb.pt"
    rec=json.loads((path.parent/"seal.json").read_text())
    assert rec["file"]==sha(path)and rec["source"]==sha(sealed(s,"evidence.pt"))
    return torch.load(path,weights_only=True,map_location="cuda")


@torch.inference_mode()
def measure(s):
    if s not in data.TRAIN:
        raise ValueError("training and four calibration objects only")
    setup()
    z,obj=references(s)
    manifest=json.loads((STORE/s/"manifest.json").read_text())
    raw=[]
    for t in manifest["frames"]:
        if t["role"]=="map":
            p=STORE/t["depth"]
            assert sha(p)==manifest["hashes"][t["depth"]]
            raw.append(cv2.imread(str(p),cv2.IMREAD_UNCHANGED))
    observed=torch.tensor(np.stack(raw).astype("f")/1000.,device="cuda")
    ok=(z>=.3)&(z<=8.)
    measured=(observed>=.3)&(observed<=8.)
    center,flank=clearances(z,obj)
    ids,x=predictions(s)
    masks=tests(x)
    groups={"object":obj&ok,"missing":obj&ok&~measured,"measured":obj&ok&measured,
            "front":center,"sides":flank,"other":~obj&ok,"near_object":obj&(z>.15)&(z<.30)}
    rows=[]
    for label,mask in groups.items():
        count=int(mask.sum())
        pos=mask.flatten()[ids.long()]
        targets=z.flatten()[ids.long()]
        for arm,m in masks.items():
            chosen=m&pos
            dz=x[:,0][chosen]-targets[chosen]
            rows.append(dict(scene=s,role=label,arm=arm,n=count,selected=int(pos.sum()),used=int(chosen.sum()),
               no_return=int((mask&(observed==0)).sum()),near_return=int((mask&(observed>0)&(observed<.3)).sum()),
               raw10=int((mask&measured&((z-observed).abs()<=.10)).sum()),
               raw2=int((mask&measured&((z-observed).abs()<=.02)).sum()),
               ok10=int((dz.abs()<=.10).sum()),ok2=int((dz.abs()<=.02).sum()),
               close=int((dz<-.1).sum()),far=int((dz>.1).sum()),abs_m=float(dz.abs().double().sum())))
    emit.save("stereo_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        {"propose":propose,"measure":measure}[sys.argv[1]](sys.argv[2])
    else:
        verify_group(ROOT,"object_train",48)
        tasks={s:(set(),"v7_stereo",["propose",s],[f"object_study/stereo/{s}/seal.json",f"object_study/stereo/{s}/rgb.pt"])
               for s in data.TRAIN}
        deps=set(tasks)
        for s in data.TRAIN:
            tasks["read_"+s]=(deps,"v7_stereo",["measure",s],[f"results/stereo_{s}.csv"])
        run("stereo",tasks,3)
        emit.save("stereo_inputs",[json.loads((DEST/s/"seal.json").read_text())for s in data.TRAIN])
        emit.save("stereo_readouts",[r for s in data.TRAIN for r in read(ROOT/"results"/("stereo_"+s+".csv"))])
