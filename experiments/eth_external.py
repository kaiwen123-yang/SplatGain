"""Stage calibrated ETH3D samples for the same independent binary and original mapping parameters."""
import os
import csv
import re
import sys
import json
from unittest.mock import patch
from pathlib import Path
from scipy.spatial.transform import Rotation
import cv2
import numpy as np
from experiments.eth_data import Video,source,ROOT,PUB,FILES,VIEWS,digest,read,publish
from experiments import v3l_external as baseline


def configure(raw,K,sensor):
    fx,fy = K.diagonal()[:2]
    cx,cy = K[:2,2]
    if sensor=="okvis2.yaml":
        assert raw.count("image_dimension: [160, 120]")==3 and raw.count("detection_threshold: 8.0")==1
        for key,u,v in (("focal_length",fx,fy),("principal_point",cx,cy)):
            raw,count = re.subn(r"(?m)^(\s*"+key+r": )\[[^]]+\]",
                          lambda m:m[1]+f"[{u:.13f}, {v:.13f}]",raw)
            assert count==3
    elif sensor=="se2.yaml":
        for key,val in (("fx",fx),("fy",fy),("cx",cx),("cy",cy)):
            raw,count = re.subn(r"(?m)^([ \t]*"+key+r": )[0-9.]+[ \t]*$",
                                  lambda m:m[1]+f"{val:.13f}",raw)
            assert count==1
        for key,v in (("width",160),("height",120),("scale",.0002),("depth_scaling_factor",.0002)):
            value, = re.findall(r"(?m)^\s*"+key+r": ([0-9.]+)\s*$",raw)
            assert float(value)==v
    return raw


def stage(data,env,scene,folder):
    video = Video(scene)
    try:
        (depth,rgb,T,K),ids,meta = source(video,data.name)
        names,poses = [],[]
        root = folder/"mav0"
        for key in ("rgb0","depth0","cam0","cam1"):
            (root/key/"data").mkdir(parents=True,exist_ok=True)
        for i,c,z,t in zip(ids,rgb,depth,T,strict=True):
            key = f"{i:06d}.png"
            name = root/"rgb0/data"/key
            dep = root/"depth0/data"/key
            if not name.exists():
                assert cv2.imwrite(str(name),c[:,:,::-1])
            if not dep.exists():
                assert cv2.imwrite(str(dep),z)
            for camera in ("cam0","cam1"):
                linked = root/camera/"data"/key
                if not linked.exists():
                    os.link(name,linked)
                assert name.samefile(linked)
            assert np.array_equal(cv2.imread(str(name))[:,:,::-1],c)
            assert np.array_equal(cv2.imread(str(dep),-1),z)
            ns = round(float(video.times[i])*1.e9)
            names.append([ns,key])
            poses.append([ns,*t[:3,3],*Rotation.from_matrix(t[:3,:3]).as_quat()])
        for key in ("rgb0","depth0","cam0","cam1","pose"):
            p = root/("gt_trajectory.csv" if key=="pose" else key+"/data.csv")
            with p.open("w",newline="") as f:
                writer = csv.writer(f,lineterminator="\n")
                writer.writerow("timestamp px py pz qx qy qz qw".split() if key=="pose" else
                                ["#timestamp [ns]","filename"])
                writer.writerows(poses if key=="pose" else names)
        cfg = folder/"config"
        cfg.mkdir(exist_ok=True)
        prior = Path(os.environ["BASE"])/"smooth/external/1_desk"
        check, = read(prior/"verified.csv")
        assert check["config"]==digest(prior/"config/okvis2.yaml") and check["mapping"]==digest(prior/"config/se2.yaml")
        for file in ("okvis2.yaml","se2.yaml","optimization_params_tum_rgbd_gs.json"):
            data_in = (prior/"config"/file).read_text()
            result = configure(data_in,K,file)
            (cfg/file).write_text(result)
        return names,dict(scene=scene,planned=meta["scheduled"],writes=len(names),skipped=meta["missing"],
                    track=meta["track"],sensor=meta["sensor"],width=160,height=120,detection=8,
                    config=digest(cfg/"okvis2.yaml"),mapping=digest(cfg/"se2.yaml"))
    finally:
        video.close()


def run(s,mode):
    assert s in FILES and mode in VIEWS
    env = Path(os.environ["GOENV"])
    with patch.object(baseline,"stage",stage):
        baseline.run(ROOT/mode,env,s)
    d = ROOT/mode/"external"/s
    meta, = read(d/"verified.csv")
    assert meta["binary"]==baseline.BINARY and meta["global20"]=="1"
    p = next((d/"goRun/gs/merged").glob("*/point_cloud.ply"))
    assert meta["sha"]==digest(p)
    publish(PUB,s+"_"+mode+"_external",[meta])


if __name__=="__main__":
    cv2.setNumThreads(1)
    run(sys.argv[1],sys.argv[2])
