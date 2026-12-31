"""Run a public NPZ and verify independent playback from the serialized maps alone."""
import json
import os
import subprocess
import sys
from unittest.mock import patch

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read,TUM
from experiments.v4_controls import save
from experiments.v3ad_sensor import source_folder
from experiments.v8_protected_release import NAME,audit
from experiments.v8_native import NATIVE,verify
from experiments.v8_direction_check import LIB,verify as module_check
from experiments.v8_support_field import LIB as SUPPORT

DEST=ROOT/"prefetch_replay"


def launch():
    verify()
    module_check()
    assert sha(SUPPORT)==json.loads((SUPPORT.parent/"module.json").read_text())["module"]
    row,=read(ROOT/"results/protected_inference.csv")
    weights=ROOT/"release"/NAME
    audit(weights,row)
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_color_process","--input",
                    *(source_folder(k,4)for k in TUM),"--destination",DEST,"--native",NATIVE,
                    "--weights",weights,"--sha256",row["sha256"],"--direction",LIB,"--module-sha256",sha(LIB),
                    "--channels","3","--background","--support",SUPPORT,"--support-sha256",sha(SUPPORT),
                    "--strength","1","--prefetch"],check=True)


def play(i):
    folder=DEST/f"{i:04d}"
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_read","--field",folder/"field.bin",
        "--cameras",folder/"tracker/mav0/gt_trajectory.csv","--index","0","--out",folder/"standalone"],check=True)


def audit_view(i):
    from PIL import Image
    import numpy as np
    import torch
    from experiments.v8_store import init,gpu
    from experiments.v8_radiance import layers,projected
    from experiments.v8_grade import join
    from experiments import v8_panel
    from splatgain.v8_read import camera
    from splatgain.v8_context import split
    from splatgain.v8_unranged import apply,mass,angular
    from splatgain.v7_stream import checked_stream
    init()
    s=TUM[i]
    folder=DEST/f"{i:04d}"
    root=folder/"tracker/mav0"
    f=folder/"field.bin"
    item=json.loads((folder/"result.json").read_text())
    reg=json.loads((DEST/"session.json").read_text())
    signed,=read(ROOT/"results/protected_inference.csv")
    assert reg["model"]==signed["sha256"] and reg["records"][i]==item
    assert reg["prefetch"]==reg["strength"]==1 and reg["channels"]==3
    assert item["sensor"]==checked_stream(root/"coarse.bin",item["writes"])
    old,=[v for v in read(ROOT/"results/prefetch_clock.csv")if v["arm"]=="ahead"and v["scene"]==s and v["rep"]=="0"]
    assert item["camera"]==sha(root/"gt_trajectory.csv")==old["camera"]
    assert int(old["writes"])==item["writes"]and f.stat().st_size==item["size"]==int(old["size"])
    assert sha(f)==item["field"]
    body,table=split(f.read_bytes(),"cuda")
    pair=layers(body)
    poses=gpu(camera(root/"gt_trajectory.csv",0)[None])
    K=gpu([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    orig=v8_panel.dot
    def standalone(fields,ctx,mode):
        if mode!="unranged":
            return orig(fields,ctx,mode)
        k,v,c,_,_,_,_,lost=ctx
        a,b=projected(fields,v,k[0],480,640,lost)
        z,x=join(a,b,"mix_rgb")
        t=mass(a,b)
        t[lost]=0.
        d=angular(k[0],torch.linalg.inv(v)[:,:3,:3],480,640)
        y=apply(x,t,d,table)
        return z,(255.*y).clamp(0,255).byte()
    with torch.inference_mode():
        frame=(K[None],poses,None,None,None,None,None,torch.zeros(1,device=poses.device,dtype=torch.bool))
        z,pic=standalone(pair,frame,"unranged")
        expected=np.array(Image.open(folder/"standalone/rgb.png"))
        actual=pic[0].cpu().numpy()
        diff=np.abs(actual.astype("i")-expected)
        assert np.array_equal(z[0].cpu().numpy(),np.load(folder/"standalone/depth_m.npy",allow_pickle=False))
        assert int(diff.max())<=1
        samples=[r for r in v8_panel.maps(s,False)if r[0] in ("compact","separate")]
        with patch.object(v8_panel,"dot",standalone):
            results=v8_panel.score(s,samples+[("ahead",pair,"unranged")])
            v8_panel.validate(s,results)
    save("prefetch_public_"+s,[dict(scene=s,writes=item["writes"],points=len(pair[0][0])+len(pair[1][0]),
         same_depth=1,covered=int((z>0).sum()),changed=int((diff>0).sum()),max_error=int(diff.max()),
         size=item["size"],field=item["field"])])
    save("prefetch_replay_"+s,results)


def queue():
    assert (ROOT/"receipts/prefetch_clock.exit").read_text().strip()=="0"
    outputs=["prefetch_replay/session.json"]+[f"prefetch_replay/{i:04d}/{p}"for i in range(4)
                                                    for p in ("field.bin","result.json")]
    jobs={"build":(set(),"v8_prefetch_replay",["build"],outputs)}
    for i,s in enumerate(TUM):
        folder=f"prefetch_replay/{i:04d}/standalone"
        jobs["play_"+s]=({"build"},"v8_prefetch_replay",["play",str(i)],[f"{folder}/{k}"for k in ("rgb.png","depth_m.npy")])
        jobs["check_"+s]=({"play_"+s},"v8_prefetch_replay",["check",str(i)],
                        [f"results/prefetch_public_{s}.csv",f"results/prefetch_replay_{s}.csv"])
    run("prefetch_replay",jobs,2)
    for key in ("prefetch_public","prefetch_replay"):
        save(key,[q for s in TUM for q in read(ROOT/f"results/{key}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["build"]:
        launch()
    else:
        _,key,n=sys.argv
        {"play":play,"check":audit_view}[key](int(n))
