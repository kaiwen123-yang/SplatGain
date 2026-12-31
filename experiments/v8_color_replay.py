"""Rebuild from the public TUM model. Decode independently of the experiment tree and rescore 14 other views."""
import json
import os
import subprocess
import sys
from unittest.mock import patch
import numpy as np

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v3ad_sensor import source_folder
from experiments.v8_protected_release import NAME,audit
from experiments.v8_native import NATIVE,verify
from experiments.v8_direction_check import LIB,verify as module_check

CASES=("flat","luma","vector")
WIDTHS=(0,1,3)
DEST=ROOT/"color_public"


def replay(a):
    verify()
    module_check()
    meta,=read(ROOT/"results/protected_inference.csv")
    path=ROOT/"release"/NAME
    audit(path,meta)
    folder=DEST/a
    channels=WIDTHS[CASES.index(a)]
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_color_process","--input",source_folder("1_desk",4),
        "--destination",folder,"--native",NATIVE,"--weights",path,"--sha256",meta["sha256"],
        "--direction",LIB,"--module-sha256",sha(LIB),"--channels",str(channels),"--batch","2"],check=True)
    subprocess.run([sys.executable,"-B","-m","splatgain.v8_read","--field",folder/"0000/field.bin",
        "--cameras",folder/"0000/tracker/mav0/gt_trajectory.csv","--index","0","--out",folder/"one"],check=True)


def assess():
    from PIL import Image
    import torch
    from experiments import v8_panel
    from experiments.v8_store import init,gpu
    from experiments.v8_radiance import layers,draw
    from splatgain.v8_read import camera
    init()
    meta,=read(ROOT/"results/protected_inference.csv")
    baseline=json.loads((ROOT/"validation/1/odds/session.json").read_text())["records"]
    ref=baseline[-1]
    assert ref["writes"]==72
    rows=[]
    with torch.inference_mode():
        scene="1_desk"
        fields=[r for r in v8_panel.maps(scene,False)if r[0]in ("compact","separate")]
        for a,d in zip(CASES,WIDTHS,strict=True):
            folder=DEST/a
            r=json.loads((folder/"session.json").read_text())
            assert r["model"]==meta["sha256"] and r["direction"]==sha(LIB) and r["channels"]==d
            v,=r["records"]
            assert all(v[k]==ref[k]for k in ("sensor","registration","camera","writes","total_old","total_new"))
            path=folder/"0000/field.bin"
            assert path.stat().st_size==v["size"] and sha(path)==v["field"]
            buffers=layers(path.read_bytes())
            assert all(q.shape[-1]==d for _,q in buffers)
            view=gpu(camera(folder/"0000/tracker/mav0/gt_trajectory.csv",0)[None])
            background=torch.zeros(1,dtype=torch.bool,device="cuda")
            z,rgb=draw(buffers,view,gpu([[525.,0,320.],[0,525.,240.],[0,0,1.]]),480,640,background)
            separate=np.array(Image.open(folder/"one/rgb.png"))
            actual=(255.*rgb[0]).clamp(0.,255.).byte().cpu().numpy()
            diff=np.abs(separate.astype("i")-actual)
            assert np.array_equal(z[0].cpu().numpy(),np.load(folder/"one/depth_m.npy",allow_pickle=False))
            assert diff.max()<=1
            rows.append(dict(arm=a,channels=d,writes=v["writes"],points=v["total_old"]+v["total_new"],
                         size=v["size"],common=int((z>0.).sum()),rgb_changes=int((diff>0).sum()),
                         max_code=int(diff.max()),field=v["field"]))
            fields.append((a,buffers,"directional"))
        original=v8_panel.dot
        def render(pair,ctx,mode):
            if mode!="directional":
                return original(pair,ctx,mode)
            K,V,c,_,_,_,_,lost=ctx
            z,rgb=draw(pair,V,K[0],*c.shape[1:3],lost)
            return z,(255.*rgb).clamp(0.,255.).byte()
        with patch.object(v8_panel,"dot",render):
            scores=v8_panel.score(scene,fields)
        v8_panel.validate(scene,scores)
        assert all(t["views"]==14 for t in scores)
    save("color_public",rows)
    save("color_public_score",scores)


def queue():
    jobs={a:(set(),"v8_color_replay",[a],[f"color_public/{a}/{p}"for p in
                         ("session.json","0000/field.bin","one/rgb.png","one/depth_m.npy")])for a in CASES}
    jobs["read"]=(set(CASES),"v8_color_replay",["read"],["results/color_public.csv","results/color_public_score.csv"])
    run("color_public",jobs,2)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1:]==["read"]:
        assess()
    else:
        replay(sys.argv[1])
