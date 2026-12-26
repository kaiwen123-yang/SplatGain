"""Post-hoc narrow-foreground support, with raw, sampled and admitted rays kept separate."""
from collections import Counter
from pathlib import Path
import os
import sys
import json
import cv2
import torch
import numpy as np
from scipy.spatial import cKDTree
from experiments.v3z_protocol import DEV,DOMAIN,PUB,read,publish
from experiments.v3l_score import query_list
from splatgain.v3.tum import pairs,poses,verify_track
from splatgain.v3i_fusion import pose_cost
from splatgain.v3w_field import admission
from splatgain.v3z_edges import support,evaluate,rates


def sample_z(depth,xy,kind,tree):
    if kind=="raw":
        u,v = np.rint(xy).astype(np.int64).T
    elif kind=="sample":
        u,v = (np.floor((xy-1.)/4.+.5).astype(np.int64)*4+1).T
    elif kind=="admitted":
        if tree is None:
            return np.zeros(len(xy))
        distance,idx = tree.query(xy,workers=1)
        u,v = tree.data[idx].astype(np.int64).T
    else:
        raise ValueError(kind)
    valid = (u>=0)&(u<640)&(v>=0)&(v<480)
    if kind=="admitted":
        valid &= distance<=9.
    return np.where(valid,depth[v.clip(0,479),u.clip(0,639)],0.)


def observe(s):
    data = DOMAIN["smooth"]
    os.chdir(data)
    root = data/"data"/("rgbd_dataset_freiburg"+s)
    seq,_ = pairs(root)
    tracking = verify_track(seq,read(data/f"tracks/{s}.csv"))
    reference = poses(root,[r[0] for r in seq])
    ids = sorted(i for i in tracking if i%8==0)
    ix,ok = admission(torch.arange(len(ids)),3)
    keep = [i for i in ids if seq[i][0] in reference]
    origin = tracking[keep[0]]@np.linalg.inv(reference[seq[keep[0]][0]])
    truth = np.stack([origin@reference[seq[i][0]] for i in keep])
    estimate = np.stack([tracking[i] for i in keep])
    storage = []
    for i in keep:
        file = root/json.loads(seq[i][2])["depth"]
        depth = cv2.imread(str(file),-1).astype("d")/5000.
        j = ids.index(i)
        index = ix[j,ok[j]].numpy()
        u,v = (index%160)*4+1,(index//160)*4+1
        valid = (depth[v,u]>=.3)&(depth[v,u]<=8.)
        tree = cKDTree(np.c_[u[valid],v[valid]]) if valid.any() else None
        storage.append((depth,tree))
    result = {}
    control = Counter()
    for i,q in query_list(s):
        if q.pose is None:
            continue
        z = q.depth.astype("d")
        masks = support(z)
        # Uses the held depth as source for this diagnostic alone. Cannot be a mapper.
        x,y = np.meshgrid(np.arange(640),np.arange(480))
        self_z = sample_z(z,np.stack((x.ravel(),y.ravel()),1),"sample",None).reshape(z.shape)
        control.update(evaluate(z,self_z,masks))
        neighbors = np.argsort(pose_cost(estimate,q.pose),kind="stable")[:9]
        assert len(neighbors)==9
        for r,(region,_) in masks.items():
            v,u = np.where(region)
            pts = np.stack([u,v,np.ones_like(u)],1)@np.linalg.inv(q.K).T*z[v,u,None]
            points = pts@q.pose[:3,:3].T+q.pose[:3,3]
            for kind,cams in (("estimate",estimate),("mocap",truth)):
                for level in ("raw","sample","admitted"):
                    count = result.setdefault((r,kind,level),Counter())
                    status = np.zeros((len(points),9),dtype="i1")
                    hits = np.zeros_like(status)
                    for rank,j in enumerate(neighbors):
                        T = cams[j]
                        cam = (points-T[:3,3])@T[:3,:3]
                        d = cam[:,2]
                        xy = cam[:,:2]/d.clip(.1)[:,None]*q.K.diagonal()[:2]+q.K[:2,2]
                        inside = (d>=.3)&(d<=8.)&(xy[:,0]>=-.5)&(xy[:,0]<639.5)&(xy[:,1]>=-.5)&(xy[:,1]<479.5)
                        depth,tree = storage[j]
                        sample = sample_z(depth,xy,level,tree)
                        valid = inside&(sample>=.3)&(sample<=8.)
                        diff = sample-d
                        status[:,rank] = np.select((~valid,abs(diff)<=.02,abs(diff)<=.10,diff>.10),
                                                   (0,1,2,3),default=4)
                        hits[:,rank] = valid
                    ok2 = (status==1).sum(1)
                    ok10 = ok2+(status==2).sum(1)
                    count.update(dict(sites=len(points),at_least_one_valid=int((hits.sum(1)>0).sum()),
                                      one_ok2=int((ok2>0).sum()),two_ok2=int((ok2>=2).sum()),
                                      one_ok10=int((ok10>0).sum()),two_ok10=int((ok10>=2).sum()),
                                      four_ok10=int((ok10>=4).sum()),tested=int(hits.sum()),
                                      disputed=int((status==3).sum()),closer=int((status==4).sum())))
    out = []
    for (radius,camera,level),r in result.items():
        assert r["sites"]==control[f"r{radius}_ridge"]
        out.append(dict(scene=s,radius=radius,camera=camera,resolution=level,common_writes=len(keep),
                    **r,**{k+"_pct":100.*r[k]/r["sites"] for k in
                              ("one_ok2","two_ok2","one_ok10","two_ok10","four_ok10")}))
    print(s,len(keep),rates(control)["r3_ok10_pct"],flush=True)
    return dict(scene=s,**rates(control)),out


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    stats,coverage = [],[]
    for s in DEV:
        a,b = observe(s)
        stats.append(a)
        coverage += b
    publish(PUB,"ridge_same_view",stats)
    publish(PUB,"ridge_evidence",coverage)
