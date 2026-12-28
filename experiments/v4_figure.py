"""Two extrema of the same measured pixel difference. No private input."""
import os
from pathlib import Path
import numpy as np
from experiments.v4_sources import ROOT,TUM,read,preload,sha


def numeric(s):
    folder=ROOT/"run/native1"/s
    a,b=[read(folder/"views"/(name+".csv")) for name in ("base","joint")]
    for x,y in zip(a,b,strict=True):
        assert x["index"]==y["index"] and x["valid"]==y["valid"]
        yield int(y["ok10"])-int(x["ok10"]),s,int(x["index"]),x,y


def figure():
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from experiments.v4_read import samples
    from experiments.eth_maps import draw,planes
    from splatgain.v3x_compact import unpack
    torch.set_num_threads(1)
    preload()
    items=[x for s in TUM for x in numeric(s)]
    assert len(items)==81
    fig,axes=plt.subplots(2,4,figsize=(16,7.65),facecolor="#f7f8fa")
    fig.subplots_adjust(left=.022,right=.978,bottom=.118,top=.827,wspace=.036,hspace=.28)
    fig.text(.022,.939,"SplatGain    /    Where did the new map help?",fontsize=22,weight="bold",color="#142b3f")
    fig.text(.022,.89,"Largest net gain and loss among 81 held-out TUM views    •    Same input trajectory    •    Reopened 16-byte Gaussian fields",fontsize=12,color="#385164")
    for axes_row,(delta,s,i,x,y) in zip(axes,[max(items),min(items)],strict=True):
        folder=ROOT/"run/native1"/s
        j,T,c,d,K,geo,*_=next(row for row in samples(s,"symmetric") if row[0]==i)
        valid=geo[0]
        assert int(valid.sum())==int(x["valid"])
        arrays=[c]
        labels=[f"fr1/{s[2:]}   ·   {i}   /   RGB-D"]
        ok=[]
        for label,row in zip(("base","joint"),(x,y),strict=True):
            field=folder/label/"field.sg16"
            expected,=[q for q in read(ROOT/"results"/("native1_"+s+".csv"))if q["arm"]==label]
            assert sha(field)==expected["field"]
            with torch.inference_mode():
                rgb,z=draw(planes(torch.from_numpy(unpack(field.read_bytes())).cuda()),T,K,d.shape)
            mask=valid&(z>0)&(np.abs(z.astype("d")-d)<=.1)
            assert mask.sum()==int(row["ok10"])
            assert int(np.square(rgb.astype("i4")-c).sum(dtype="i8"))==int(row["sse"])
            arrays.append(rgb)
            labels.append(("v3" if label=="base" else "v4")+f"    /    {100*mask.sum()/valid.sum():.2f}% within 10 cm")
            ok.append(mask)
        change=np.zeros_like(c)
        change[:]=(16,34,51)
        change[~valid]=(63,75,88)
        change[ok[1]&~ok[0]]=(34,225,186)
        change[ok[0]&~ok[1]]=(255,114,59)
        arrays.append(change)
        labels.append(f"Net change    {delta:+,} pixels")
        for ax,im,label in zip(axes_row,arrays,labels,strict=True):
            ax.imshow(im,interpolation="nearest")
            ax.set_title(label,fontsize=12,loc="left",color="#19334b",weight="semibold")
            ax.axis("off")
    fig.legend(handles=[Patch(color=color,label=label)for color,label in [
        ("#22e1ba","Repaired"),("#ff723b","Damaged"),("#102233","Unchanged"),("#3f4b58","Invalid reference")]],
        loc="lower left",bbox_to_anchor=(.017,.035),ncol=4,frameon=False,fontsize=10)
    fig.text(.978,.065,"RGB © J. Sturm et al., TUM RGB-D Benchmark, CC BY 4.0",ha="right",fontsize=9,color="#526474")
    fig.text(.978,.036,"Renders and depth transitions by SplatGain    /    Symmetric front end, seed 11",ha="right",fontsize=9,color="#526474")
    fig.savefig(ROOT/"results/extremes.png",dpi=125)
    plt.close(fig)


if __name__=="__main__":
    figure()
