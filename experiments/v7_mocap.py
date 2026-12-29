"""Frozen proposed camera increments compared to TUM motion capture after sealing."""
import json
import os
import sys
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_neighbors import load as material_data
from experiments.v7_flow import edges
from experiments.v7_anchor import restore as anchor
from experiments.v7_train import restore as early
from experiments.v7_choice import restore as optical
from experiments.v7_material import restore as material
from experiments.v7_sources import HERE,EXPECTED,source as transfer,folder
from experiments.v7_profile import get_signals
from experiments.v7_register import reference
from experiments.v7_map import ROOT,TUM,source,read,setup,sha,atomic,run,emit
from experiments.v7_causes import camera
from experiments.v3ad_sensor import source_folder
from experiments.v5_data import source as origin
from splatgain.v7_observe import packet
from splatgain.v7_alternatives import tables
from splatgain.v7_catalog import catalog
from splatgain.v7_pose import correct
from splatgain.v3.tum import poses,pairs
from splatgain.v3.trajectory import evaluate

COHORT=TUM+tuple(EXPECTED)
DEST=ROOT/"mocap"
MODELS={"first":early,"second":anchor,"third":optical,"fourth":material}
MIX=("joint","pooled","outer","both")


def acquire(s):
    if s in TUM:
        b,_=material_data(s)
        T=source(s,"direct")[3]
        return b,T
    c,z,k,T,g=transfer(s)
    b=packet(c,z,k,T,g,prepared=None,batch=6)
    b["signals"]=torch.tensor(get_signals(T,edges(c,z,k),reference(c,z,k,T,g)),device="cuda")
    b["alternatives"]=tables(b,k,*z.shape[1:]).half().float()
    depth=b["g"].new_tensor(z.astype("f")/5000.)
    x,idx=catalog(b,k,depth)
    b.update(material=x.half().float(),index=idx)
    return b,T


@torch.inference_mode()
def predict(s):
    setup()
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.27)
    b,T=acquire(s)
    d=DEST/s
    d.mkdir(exist_ok=True,parents=True)
    out={"original":T,"graph":correct(T,b["signals"][:,23:29].cpu().numpy()),
         "photo":correct(T,b["signals"][:,29:35].cpu().numpy()),
         "combination":correct(T,b["signals"][:,35:41].cpu().numpy())}
    for name,restore in MODELS.items():
        for kind in MIX:
            for j in (11,29,47):
                model,h=restore(kind,j)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    dx=model(b,"live",write=False)["x"]
                assert dx.isfinite().all()and not dx[0].any()
                out[f"{name}_{kind}_{j}"]=camera(T,dx)
                del model
            print(s,name,kind)
    f=d/"poses.npz"
    np.savez(f,**out)
    atomic(d/"seal.json",dict(scene=s,observations=len(T),file=sha(f),groups=len(out)))


def assess(s):
    p=DEST/s
    seal=json.loads((p/"seal.json").read_text())
    assert sha(p/"poses.npz")==seal["file"]
    clock=origin(s) if s in TUM else HERE/"inputs"/s/"tracker/mav0"
    ids=[int(v["filename"][:6])for v in read(clock/"rgb0/data.csv")]
    root=source_folder(s,4)if s in TUM else folder(s)
    events=pairs(root)[0]
    refs=poses(root,[r[0]for r in events])
    times=[events[i][0] for i in ids]
    keys=np.flatnonzero([t in refs for t in times])
    actual=np.stack([refs[times[i]]for i in keys])
    assert len(ids)==seal["observations"] and all(i%8==0 for i in ids)
    rows=[]
    with np.load(p/"poses.npz")as values:
        assert len(values.files)==seal["groups"]==52
        start=values["original"]
        for k in values.files:
            tr=values[k]
            assert np.array_equal(start[0],tr[0]) or np.allclose(start[0],tr[0],atol=1.e-7)
            quality=evaluate(tr[keys],actual)
            rows.append(dict(scene=s,arm=k,writes=len(ids),referenced=len(actual),
              translation_mm=1000*np.mean(np.linalg.norm(tr[:,:3,3]-start[:,:3,3],axis=1)),
              rotation_deg=np.mean(Rotation.from_matrix(tr[:,:3,:3]@start[:,:3,:3].transpose(0,2,1)).magnitude())*180/np.pi,
              **quality))
    emit.save("mocap_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"propose":predict,"assess":assess}[sys.argv[1]](sys.argv[2])
    else:
        tasks={s:(set(),"v7_mocap",["propose",s],[f"mocap/{s}/seal.json",f"mocap/{s}/poses.npz"])for s in COHORT}
        deps=set(tasks)
        for s in COHORT:
            tasks["measure_"+s]=(deps,"v7_mocap",["assess",s],[f"results/mocap_{s}.csv"])
        run("mocap",tasks,3)
        data=[q for s in COHORT for q in read(ROOT/"results"/("mocap_"+s+".csv"))]
        emit.save("mocap",data)
