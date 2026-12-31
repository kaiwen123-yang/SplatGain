"""Two English-caption-ready plates from the same public desk2 files as the review film."""
import os
import numpy as np
import cv2
import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_footage import DIFF,PALETTE
from experiments.v8_film import frames
from experiments.v8_ray_compare import library
from experiments.v8_store import init


@torch.inference_mode()
def make():
    init()
    cv2.setNumThreads(1)
    src=frames("1_desk2",library())
    refs=[row for row in read(ROOT/"results/film_views.csv")if row["method"]=="expected"and row["scene"]=="1_desk2"]
    target=ROOT/"figures"
    rows=[]
    for index,label in ((15,"surface"),(4,"chair")):
        images,masks,values=src[index-1]
        record=values["expected"]
        assert all(str(v)==refs[index-1][k]for k,v in record.items())
        a,b=masks["expected"]
        delta=np.zeros_like(a)
        delta[a>0]=1
        delta[(a==1)&(b==1)]=2
        delta[(a>1)&(b==1)]=3
        delta[(a==1)&(b>1)]=4
        gap=np.full((324,6,3),255,dtype="u1")
        def strip(items):
            m,n,p=(cv2.resize(x,(432,324),interpolation=cv2.INTER_AREA)for x in items)
            return np.hstack([m,gap,n,gap,p])
        panel=np.vstack([strip(images),np.full((6,1308,3),255,dtype="u1"),
                         strip([DIFF[delta],PALETTE[a],PALETTE[b]])])
        path=target/("matched_"+label+".png")
        assert not path.exists()
        assert cv2.imwrite(str(path),panel[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,7])
        assert np.array_equal(cv2.imread(str(path),cv2.IMREAD_COLOR)[:,:,::-1],panel)
        rows.append(dict(**record,file=path.name,sha256=sha(path)))
    save("matched_plates",rows)


if __name__=="__main__":
    import sys
    os.umask(0o077)
    if sys.argv[1:]==["make"]:
        make()
    elif not sys.argv[1:]:
        run("matched_plates",{"draw":(set(),"v8_plate",["make"],
                    ["figures/matched_surface.png","figures/matched_chair.png","results/matched_plates.csv"])},1)
    else:
        raise ValueError("unknown phase")
