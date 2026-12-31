"""Render the exact timed public TUM files. No private sequence or gallery selection at the camera level."""
import numpy as np
import torch
import cv2

from experiments.v4_queue import ROOT, sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_panel import dot
from experiments.v8_store import gpu, init, parts
from experiments.v5_score import probes, geometry
from experiments.v8_budget import TUM, path
from experiments.v3h_render import scene as load_go


def render_scene(s):
    assert s in TUM
    clocks = [r for r in read(ROOT/"results/budget.csv") if r["scene"]==s and r["rep"]=="0"]
    expected = {r["arm"]:r for r in read(ROOT/"results/budget_score.csv") if r["scene"]==s}
    fields = {}
    for key in ("go","all"):
        item, = [r for r in clocks if r["arm"]==key]
        f = path(0,key,int(item["position"]),s)
        assert sha(f)==item["map_id"] and int(item["foreign"])==int(item["unknown"])==0
        fields[key] = load_go(f) if key=="go" else tuple(gpu(g)for g in parts(f.read_bytes()))
    keys, images = [], []
    values = list(probes(s))
    for first in range(0,len(values),4):
        ctx = geometry(values[first:first+4])
        output = {k:dot(cloud,ctx,"mix_rgb") for k,cloud in fields.items()}
        for j in range(len(ctx[2])):
            c,d,valid = ctx[2][j],ctx[3][j],ctx[4][j]
            target = c.cpu().numpy()
            pictures, masks = [], []
            entry = dict(scene=s,rep=0,position=first+j+1,valid=int(valid.sum()))
            for key,(z,rgb) in output.items():
                residual = z[j]-d
                ok = valid & (z[j]>0) & (residual.abs()<=.10)
                near = valid & (z[j]>0) & (residual<-.1)
                far = valid & (z[j]>0) & (residual>.1)
                miss = valid & (z[j]==0)
                assert torch.equal(valid,ok|near|far|miss)
                for k,v in (("ok",ok),("near",near),("far",far),("miss",miss)):
                    entry[key+"_"+k] = int(v.sum())
                entry[key+"_sse"] = int((rgb[j].float()-c.float()).square().sum(dtype=torch.float64))
                label = ok.long()+near.long()*2+far.long()*3+miss.long()*4
                masks.append(label.cpu().numpy())
                pictures.append(rgb[j].cpu().numpy())
            old, new = masks
            healed = (old>1)&(new==1)
            harmed = (new>1)&(old==1)
            entry.update(fixed=int(healed.sum()),broken=int(harmed.sum()))
            assert entry["fixed"]-entry["broken"]==entry["all_ok"]-entry["go_ok"]
            keys.append(entry)
            images.append((entry,target,*pictures,old,new))
    for k in ("go","all"):
        ref=expected[k+"_0"]
        for name,col in (("ok","ok10"),("near","close"),("far","distant"),("miss","miss"),("sse","sse")):
            assert sum(q[k+"_"+name] for q in keys)==int(ref[col]),(s,k,col)
    return images


def show(items,folder):
    # A single legend and a fixed sampling rule across all four scenes.
    palette=np.array([[232,236,240],[91,127,130],[216,94,49],[79,136,197],[137,72,162]],"u1")
    def rate(row):
        return (row[0]["fixed"]-row[0]["broken"])/row[0]["valid"]
    def save_rgb(tag,a):
        p=folder/(tag+".png")
        assert cv2.imwrite(str(p),a[:,:,::-1])
        return sha(p)
    choices = {"gain":max(items,key=rate),"loss":min(items,key=rate)}
    for s in TUM:
        local=sorted((v for v in items if v[0]["scene"]==s),key=rate)
        choices[s] = local[(len(local)-1)//2]
    selected=[]
    for key,(r,c,one,two,old,new) in choices.items():
        correct=(old>1)&(new==1)
        damaged=(old==1)&(new>1)
        delta=np.zeros_like(c)+[232,236,240]
        delta[old>0]=[211,220,224]
        delta[(old==1)&(new==1)]=[157,180,184]
        delta[correct]=[7,135,107]
        delta[damaged]=[191,67,45]
        strip=[]
        for panel in (c,one,two,palette[old],palette[new],delta.astype("u1")):
            strip.append(cv2.resize(panel,(320,240),interpolation=cv2.INTER_AREA))
        gap=np.full((240,5,3),255,dtype=np.uint8)
        top=np.hstack([strip[0],gap,strip[1],gap,strip[2]])
        bottom=np.hstack([strip[5],gap,strip[3],gap,strip[4]])
        final=np.vstack([top,np.full((5,top.shape[1],3),255,np.uint8),bottom])
        selected.append(dict(label=key,**r,sha256=save_rgb(key,final)))
    save("examples",selected)


@torch.inference_mode()
def main():
    init()
    cv2.setNumThreads(1)
    folder=ROOT/"figures"
    folder.mkdir(exist_ok=True,parents=True)
    items=[record for s in TUM for record in render_scene(s)]
    assert len(items)==81
    save("public_views",[r[0]for r in items])
    show(items,folder)


if __name__=="__main__":
    main()
