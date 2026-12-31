"""TUM-only residual checkpoint export, byte-level validation and public-input replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from experiments.v8_check import HERE,table

NAME="SplatGain-v8-odds11.npz"
PARAMETERS=42_620_266
STAGES=("protected_data","protected_color")
TAG="protected_public"


def hash_file(path):
    with path.open("rb")as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def audit(path,row):
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert row["model"]=="odds"and int(row["seed"])==11 and int(row["steps"])==480
    assert path.stat().st_size==int(row["bytes"]) and hash_file(path)==row["sha256"]
    with np.load(path,allow_pickle=False)as file:
        assert len(set(file.files))==len(file.files)==int(row["arrays"])==101
        assert "solver.sources.weight"in file and file["solver.sources.weight"].shape==(768,12)
        count=0
        for k in file.files:
            assert k.startswith(("action.","solver."))
            arr=file[k]
            assert arr.dtype==np.float32 and np.isfinite(arr).all()
            count+=arr.size
        assert count==int(row["params"])==PARAMETERS
    print("checked",path.name,count,hash_file(path))


def export():
    import torch
    from experiments.v4_queue import ROOT
    from experiments.v4_controls import save
    from experiments.v8_condition_data import TRAIN,DIAGNOSTIC,verify
    from experiments.v8_export import EXPECTED
    from experiments.v8_store import V7
    from splatgain.v8_weights import load_weights
    from splatgain.v8_residual import ProtectedEditor
    torch.set_num_threads(1)
    rec=ROOT/"receipts"
    def signed(group,key):
        info=json.loads((rec/(group+".json")).read_text())
        entry=rec/(group+"_"+key+".json")
        assert not info["failed"]and hash_file(entry)==info["done"][key]
        child=json.loads(entry.read_text())
        assert child["exit"]==0
        for f,h in child["outputs"].items():
            assert hash_file(ROOT/f)==h
        return child
    for s in TRAIN+DIAGNOSTIC:
        seal=json.loads((V7/"inputs"/s/"seal.json").read_text())
        assert seal["scene"]==EXPECTED[int(s[3])] and seal["count"]==12
        assert hash_file(V7/"inputs"/s/"target.npz")==seal["files"]["target.npz"]
        assert verify(s)["frames"]==12
        for group in STAGES:
            signed(group,s)
    for group,kind,steps in (("ray_learn","joint",1440),("refit","joint",480),("residual_fit","odds",480)):
        child=signed(group,"11_"+kind)
        folder=ROOT/group/kind/"11"
        reg=json.loads((folder/"verified.json").read_text())
        assert reg["kind"]==kind and reg["seed"]==11 and reg["step"]==steps
        assert reg["net"]==hash_file(folder/"model.pt")==child["outputs"][group+"/"+kind+"/11/model.pt"]
    state=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
    path=ROOT/"release"/NAME
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".part")
        with tmp.open("xb")as f:
            np.savez(f,**{k:v.numpy()for k,v in state.items()})
        tmp.replace(path)
    row=dict(file=NAME,model="odds",seed=11,params=PARAMETERS,arrays=len(state),bytes=path.stat().st_size,
             sha256=hash_file(path),source=reg["net"],pretrain=1440,refit=480,steps=480)
    audit(path,row)
    with torch.device("meta"):
        model=ProtectedEditor("odds")
    load_weights(model,path,row["sha256"])
    assert all(torch.equal(x,state[k])for k,x in model.state_dict().items())
    save("protected_inference",[row])


def replay(name):
    from experiments.v3ad_sensor import source_folder
    from experiments.v4_queue import ROOT
    from experiments.v4_sources import read
    from experiments.v8_native import NATIVE,verify
    assert name in ("first","second")
    path=ROOT/"release"/NAME
    row,=read(ROOT/"results/protected_inference.csv")
    audit(path,row)
    verify()
    dest=ROOT/TAG/name
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_deploy","--input",source_folder("1_desk",4),
           "--destination",dest,"--native",NATIVE,"--kind","odds","--weights",path,"--sha256",row["sha256"]],check=True)
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_read","--field",dest/"0000/field.bin",
                   "--cameras",dest/"0000/tracker/mav0/gt_trajectory.csv","--index","0","--out",dest/"read"],check=True)


def grade():
    import torch
    from experiments.v4_queue import ROOT
    from experiments.v4_sources import read
    from experiments.v4_controls import save
    from experiments.v8_store import parts,gpu,init
    from experiments.v8_panel import maps,score,validate
    row,=read(ROOT/"results/protected_inference.csv")
    reference=json.loads((ROOT/"complete/0/joint/session.json").read_text())["records"][0]
    init()
    with torch.inference_mode():
        scene="1_desk"
        fields=[item for item in maps(scene,False)if item[0]in ("compact","separate")]
        records=[]
        for name in ("first","second"):
            d=ROOT/TAG/name
            info=json.loads((d/"session.json").read_text())
            assert info["kind"]=="odds"and info["model"]==row["sha256"]
            item,=info["records"]
            for k in ("camera","registration","sensor","writes","total_old","total_new","size"):
                assert item[k]==reference[k]
            assert item["field"]==hash_file(d/"0000/field.bin")
            depth=np.load(d/"read/depth_m.npy",allow_pickle=False)
            assert depth.shape==(480,640)and np.isfinite(depth).all()and depth.min()>=0.
            fields.append((name,tuple(gpu(x)for x in parts((d/"0000/field.bin").read_bytes())),"mix_rgb"))
            records.append(dict(arm=name,**{k:item[k]for k in ("field","writes","size","total_old","total_new","groups")}))
        rows=score(scene,fields)
        validate(scene,rows)
        assert all(r["views"]==14 for r in rows)
        save("protected_replay",records)
        save("protected_read",rows)


def queue():
    from experiments.v4_queue import run
    tasks={"export":(set(),"v8_protected_release",["--export"],["release/"+NAME,"results/protected_inference.csv"])}
    for name in ("first","second"):
        folder=TAG+"/"+name+"/"
        tasks[name]=({"export"},"v8_protected_release",["--run",name],
              [folder+f for f in ("session.json","0000/field.bin","read/rgb.png","read/depth_m.npy")])
    tasks["grade"]=({"first","second"},"v8_protected_release",["--grade"],
                                     ["results/protected_read.csv","results/protected_replay.csv"])
    run(TAG,tasks,2)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check",type=Path)
    opt.add_argument("--campaign",action="store_true")
    opt.add_argument("--export",action="store_true")
    opt.add_argument("--run",choices=("first","second"))
    opt.add_argument("--grade",action="store_true")
    a=parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    if a.check:
        rec,=table(HERE/"protected_inference.csv")
        audit(a.check,rec)
    elif a.export:
        export()
    elif a.run:
        replay(a.run)
    elif a.grade:
        grade()
    else:
        queue()
