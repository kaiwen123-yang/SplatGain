"""Identify candidate surface intervals from the write-clock RGB-D alone."""
from pathlib import Path
import sys
import cv2
import numpy as np
from experiments.v3ao_joint import ROOT as OLD,BEFORE,RUN,samples,read,digest,publish,unpack
from experiments.v3al_motion import TRIALS,PANEL
from splatgain.v3be_surface import estimate

ROOT=RUN/"sheets"
OUT=RUN/"results/v3be"
MODE=("initial","checked")


def source(name,mode):
    if name not in PANEL or mode not in MODE:
        raise ValueError("undeclared measurement")
    folder=BEFORE/name
    old=OLD/name
    arm="checked_repair" if mode=="checked" else "stable"
    row,=[r for r in read(old/"maps.csv") if r["arm"]==arm]
    path=old/(arm+".sg16")
    assert digest(path)==row["sha"]
    poses,colors,z=[],[],[]
    for key in ("early","late"):
        d=folder/key
        camera,images=samples(d)
        if key=="late" and mode=="checked":
            delta=np.load(old/"delta.npy",allow_pickle=False)[3]
            camera=delta@camera
        poses.extend(camera)
        for f in images:
            assert int(f[:6])%8==0
            colors.append(cv2.imread(str(d/"rgb0/data"/f),1)[:,:,::-1])
            z.append(cv2.imread(str(d/"depth0/data"/f),-1))
    depth=np.stack(z).astype("d")/5000.
    depth[(depth<.3)|(depth>8.)]=0.
    rgb=np.stack(colors).astype("f")/255.
    K=np.load(folder/"calibration.npy",allow_pickle=False)
    return (depth,rgb,K,np.stack(poses)),path


def test(name,mode):
    args,path=source(name,mode)
    q,n,m=estimate(*args)
    print(name,mode,n,m,len(q),flush=True)
    for p in q[:10]:
        print(p.views,p.count,np.round(p.center,4),round(1000*p.width,2),round(1000*p.point_width,2),
              round(1000*p.span,1),round(p.contradiction/p.pitch,3),round(1000*p.pitch,2),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        for mode in MODE:
            test(name,mode)
