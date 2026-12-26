"""Development probe after failure. Only non-query RGB-D frames enter the tracking path."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import sys
import time
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments import eth_data
from experiments.eth_data import Video,ROOT,PUB,track,read,publish,digest
from experiments.v3w_recover import extrapolate
from experiments.v3v_poses import candidates,N
from splatgain.v3v_graph import consensus,solve
from splatgain.v3w_direct import pyramid,align
from splatgain.v3ab_bridge import Visible,link

STRESS = ("large_loop_1","camera_shake_1")


def estimate(video):
    history = {}
    records = []
    keyframes = []
    last = None
    dt,motion = .035,np.eye(4)
    dense = None
    for i,t in enumerate(video.times):
        if i%8==4:
            continue
        rgb,d = video.read(i)
        z = d.astype("f")/5000.
        image = Visible(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),z,video.K)
        kind = "failed"
        j = last
        fit = None
        if last is None:
            output = np.eye(4)
            kind = "origin"
        else:
            fit = link(previous,image,"flow")
            if fit is not None:
                kind = "flow"
            else:
                fit = link(previous,image,"sift")
                if fit is not None:
                    kind = "sift"
            if fit is None and i-last<=5:
                if dense is None:
                    dense = pyramid(previous_rgb.astype("f")/255.,previous.depth,video.K)
                now = pyramid(rgb.astype("f")/255.,image.depth,video.K)
                pred = extrapolate(motion,(t-video.times[last])/dt)
                adjustment,q = align(dense,now,pred)
                if adjustment is not None:
                    kind,fit = "dense",(adjustment,{})
            if fit is None and i-last>=4:
                # Restrict the search to earlier, already placed observations.
                search = sorted(keyframes,key=lambda v:float(v[1].thumb@image.thumb),reverse=True)[:4]
                for key,frame in search:
                    if key==last:
                        continue
                    x = link(frame,image,"sift")
                    if x is not None and x[1]["inliers"]>=24 and x[1]["supported"]>=15:
                        kind,j,fit = "retrieved",key,x
                        break
            output = None if fit is None else history[j]@np.linalg.inv(fit[0])
        if output is not None:
            history[i] = output
            if last is not None:
                dt,motion = t-video.times[last],np.linalg.solve(output,history[last])
            if not keyframes or i-keyframes[-1][0]>=16:
                keyframes.append((i,image))
            last,previous,previous_rgb,dense = i,image,rgb,None
        records.append(dict(index=i,accepted=int(output is not None),method=kind,prior=j if j is not None else -1,
                         inliers=(fit[1].get("inliers","") if fit is not None else "")))
        if i%200==0:
            print("online",video.name,i,len(history),kind,flush=True)
    assert not set(history).intersection(video.queries)
    return history,records


def features(video,i,engine):
    rgb,z16 = video.read(i)
    z = z16.astype("f")/5000.
    smooth = (z>.3)&(z<8.)&(cv2.dilate(z,None)-cv2.erode(z,None)<.08+.012*z)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    kp,descriptor = engine.detectAndCompute(gray,smooth.astype("u1")*255)
    im = cv2.resize(gray,(24,18),interpolation=cv2.INTER_AREA).astype(float).ravel()
    im -= im.mean()
    im /= max(np.linalg.norm(im),1.e-6)
    if not kp:
        return np.zeros((0,3)),np.zeros((0,128),"f"),im
    coord = np.array([p.pt for p in kp])
    _,ids = np.unique(np.rint(coord*.5).astype(int),axis=0,return_index=True)
    ids = ids[np.argsort([-kp[j].response for j in ids],kind="stable")[:N]]
    x,y = np.rint(coord[ids]).astype(int).T
    xyz = np.c_[coord[ids],np.ones(len(ids))]@np.linalg.inv(video.K).T*z[y,x,None]
    de = descriptor[ids]
    return xyz,np.sqrt(de/de.sum(1,keepdims=True).clip(1.e-5)),im


def graph(video,prior):
    ids = [i for i in video.writes if i in prior]
    if len(ids)<2:
        raise ValueError("not enough connected poses")
    engine = cv2.SIFT_create(nfeatures=2000,contrastThreshold=.018)
    all_frames = [features(video,k,engine) for k in ids]
    poses = np.stack([prior[k] for k in ids])
    candidates_ = candidates(poses,np.stack([x[2] for x in all_frames]))
    links = []
    for i,j in candidates_:
        A,u,_ = all_frames[i]
        B,v,_ = all_frames[j]
        if min(len(u),len(v))<8:
            continue
        forward = cv2.BFMatcher().knnMatch(u,v,k=2)
        backward = cv2.BFMatcher().match(v,u)
        pairs = [(a.queryIdx,a.trainIdx) for a,b in forward if a.distance<.84*b.distance and
                            a.distance<.75 and backward[a.trainIdx].trainIdx==a.queryIdx]
        if len(pairs)<7:
            continue
        ii,jj = np.array(pairs).T
        mask = consensus(A[ii],B[jj],np.random.default_rng([93,i,j]),near=j-i<=3)
        if mask is not None:
            links.append((i,j,A[ii][mask],B[jj][mask],1. if j-i<=8 else .65))
    revised,meta = solve(poses,links)
    assert np.allclose(revised[0],np.eye(4))
    return dict(zip(ids,revised,strict=True)),dict(proposed=len(candidates_),long_edges=sum(j-i>10 for i,j,*_ in links),**meta)


def store(video,cameras,key,elapsed):
    d = ROOT/key/"sensor"
    for name in ("tracks","reports","maps","external","scores"):
        (d/name).mkdir(exist_ok=True,parents=True)
    s = video.name
    accepted = [i for i in video.writes if i in cameras]
    assert accepted and all(k%8==0 for k in accepted)
    _,_,hash_ = video.mapping(accepted)
    path = d/"tracks"/(s+".csv")
    rows = [dict(index=i,time=video.times[i],T_wc=json.dumps(cameras[i].tolist(),separators=(",",":"))
                     if i in cameras else "") for i in video.writes]
    publish(path.parent,s,rows)
    log = dict(scene=s,mode="sensor",frames=len(video.times),scheduled=len(video.writes),written=len(accepted),
         missing=len(video.writes)-len(accepted),queries=len(video.queries),sensor=hash_,track=digest(path),
         mono=video.component_sha[0],rgbd=video.component_sha[1],localization_s=elapsed,localized_nonquery="")
    publish(d/"reports",s,[log])
    return log


def measure(video,tracks):
    # Reference poses are read only after the full input clocks, poses and graph have been saved.
    ref = video.truth()
    output = []
    for name,(cam,r) in tracks.items():
        common = sorted(i for i in video.writes if i in cam and i in ref)
        anchor = cam[common[0]]@np.linalg.inv(ref[common[0]])
        delta = np.stack([np.linalg.solve(anchor@ref[i],cam[i]) for i in common])
        distance = np.linalg.norm(delta[:,:3,3],axis=1)
        degrees = np.rad2deg(Rotation.from_matrix(delta[:,:3,:3]).magnitude())
        output.append(dict(lane=name,**r,common=len(common),reference_views=sum(i in ref for i in video.queries),
                       anchored_rmse_cm=100.*np.sqrt(np.mean(distance**2)),median_deg=float(np.median(degrees)),
                       p90_cm=100.*np.percentile(distance,90)))
    return output


def run(s):
    if s not in STRESS:
        raise ValueError("unexpected source")
    video = Video(s)
    d = ROOT/"bridge"/"cache"/s
    d.mkdir(exist_ok=True,parents=True)
    prior,existing = track(video,"sensor")
    start = time.monotonic()
    poses,log = estimate(video)
    front = time.monotonic()-start
    publish(d,"events",log)
    online = {i:poses[i] for i in video.writes if i in poses}
    initial = store(video,online,"sparse",front)
    print("first",s,len(poses),len(online),flush=True)
    refined,metadata = graph(video,online)
    elapsed = time.monotonic()-start
    linked = store(video,refined,"adjusted",elapsed)
    intersection = sorted(set(prior)&set(refined))
    old = {i:prior[i] for i in intersection}
    new = {i:refined[i] for i in intersection}
    a,b = store(video,old,"overlap_old",0.),store(video,new,"overlap_new",elapsed)
    assert a["sensor"]==b["sensor"] and initial["sensor"]==linked["sensor"]
    reported = measure(video,dict(original=(prior,existing),sparse=(online,initial),adjusted=(refined,linked),
                                  overlap_old=(old,a),overlap_new=(new,b)))
    pub = PUB/"recovery"
    pub.mkdir(exist_ok=True,parents=True)
    hits = Counter(q["method"] for q in log)
    counts = dict(scene=s,nonquery=len(log),localized=len(poses),**{k:hits[k] for k in
                ("origin","flow","sift","dense","retrieved","failed")},**metadata,front_s=front,total_s=elapsed)
    publish(pub,s+"_graph",[counts])
    publish(pub,s+"_poses",reported)
    print("sealed",counts,flush=True)
    video.close()


if __name__=="__main__":
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2201)
    run(sys.argv[1])
