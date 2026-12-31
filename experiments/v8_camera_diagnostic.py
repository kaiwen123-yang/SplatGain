"""Post hoc pose attribution on the exact signed maps. No fitting of model parameters."""
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from experiments.v3h_render import scene as load_scene
from experiments.v3l_score import measured
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import init,gpu,parts
from experiments.v8_prospective import SCENES,folder
from experiments.v8_prospective_input import INPUT,get
from experiments.v8_prospective_maps import HOME,artifact
from experiments.v8_prospective_read import PUBLIC,evidence
from experiments.v8_transfer_check import SIGNED
from experiments import v8_panel
from splatgain.v3.tum import pairs,poses,role
from splatgain.v3x_compact import unpack
from splatgain.v3af_shape import triples
from splatgain.v8_deploy import observations

MODES=("first","rigid","previous","writing")


def align(ref,estimated):
    """One rigid, unit-scale transformation from reference to the estimated coordinate system."""
    x=ref[:,:3,3]
    y=estimated[:,:3,3]
    u,s,v=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
    proper=np.diag([1.,1.,np.linalg.det(v.T@u.T)])
    R=v.T@proper@u.T
    t=y.mean(0)-R@x.mean(0)
    m=np.eye(4)
    m[:3,:3]=R
    m[:3,3]=t
    assert abs(np.linalg.det(R)-1.)<1.e-8
    return m,s


def difference(a,b):
    u=np.linalg.inv(a)@b
    distance=np.linalg.norm(u[:,:3,3],axis=1)
    deg=np.degrees(np.arccos(np.clip((np.trace(u[:,:3,:3],axis1=1,axis2=2)-1.)/2.,-1.,1.)))
    return distance,deg


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def errors(s,indices,clock,t,truth):
    keep=[j for j,i in enumerate(indices)if clock[i][0] in truth]
    c=np.stack([truth[clock[indices[j]][0]]for j in keep])
    v=t[keep]
    stamp=np.array([clock[indices[j]][0] for j in keep])
    assert np.all(np.diff(stamp)>0.)
    first=v[0]@np.linalg.inv(c[0])
    rigid,scale=align(c,v)
    e,a=difference(first@c,v)
    f,b=difference(rigid@c,v)
    assert rms(f)<=rms(e)+1.e-7
    forward=np.abs(stamp[None,:]-stamp[:,None]-1.)
    ids=forward.argmin(1)
    left=np.where(forward.min(1)<=.3)[0]
    right=ids[left]
    assert len(left)>0 and (left<right).all()
    ref=np.linalg.inv(c[left])@c[right]
    est=np.linalg.inv(v[left])@v[right]
    drift,angle=difference(ref,est)
    fields=dict(scene=s,writes=len(t),matched=len(keep),pairs=len(left),first_rms_m=rms(e),
                first_median_m=float(np.median(e)),first_rms_deg=rms(a),rigid_rms_m=rms(f),
                rigid_median_m=float(np.median(f)),rigid_rms_deg=rms(b),
                relative_rms_m=rms(drift),relative_rms_deg=rms(angle),relative_seconds=float((stamp[right]-stamp[left]).mean()),
                relative_median_m=float(np.median(drift)),rank_scale=float(scale[1]/max(scale[0],1.e-12)))
    transforms={indices[j]:t[j]@np.linalg.inv(truth[clock[indices[j]][0]])for j in keep}
    return fields,first,rigid,transforms


def line(root,record):
    item=json.loads(record)
    c=cv2.imread(str(root/item["rgb"]),cv2.IMREAD_COLOR)[:,:,::-1].copy()
    z=cv2.imread(str(root/item["depth"]),cv2.IMREAD_UNCHANGED)
    assert c.shape==(480,640,3)and z.shape==(480,640)and z.dtype==np.uint16
    return c,z,np.asarray(item["K"])


def observation(c,z,k,t):
    d=z.astype("d")/5000.
    return t,c,d,k,measured(SimpleNamespace(depth=d)),{r:triples(d,r)for r in (3,7)},None


@torch.inference_mode()
def perform(s):
    init()
    cv2.setNumThreads(1)
    assert s in SCENES and json.loads((PUBLIC/"opened.json").read_text())==evidence(SIGNED)
    meta=get(s)
    prior={r["arm"]:r for r in read(ROOT/"results/prospective_score.csv")if r["scene"]==s}
    history={r["arm"]:r for r in read(ROOT/"results/prospective_manifest.csv")if r["scene"]==s}
    assert meta["valid"] and history["go"]["valid"]=="1"
    root=folder(s)
    clock=pairs(root)[0]
    truth=poses(root,[t for t,_,_ in clock])
    src=INPUT/s/"tracker/mav0"
    t,c,z=observations(src)
    indices=[int(r["filename"][:6])for r in read(src/"rgb0/data.csv")]
    stats,anchor,rigid,transforms=errors(s,indices,clock,t,truth)
    fields=[]
    for k in ("compact","separate","odds_11","go"):
        f=INPUT/s/"seed.sg16"if k=="compact"else artifact(s)if k=="go"else HOME/s/(k+".bin")
        assert sha(f)==history[k]["field"]
        cloud=((gpu(unpack(f.read_bytes())),)if k=="compact"else load_scene(f)if k=="go"
               else tuple(gpu(v)for v in parts(f.read_bytes())))
        fields.append((k,cloud,"mix_rgb"))
    available=sorted(transforms)
    fallback=[]
    def images(scene):
        assert scene==s
        if mode=="writing":
            for j,i in enumerate(indices):
                rgb,depth,K=line(root,clock[i][2])
                assert i%8==0 and role(i,40)=="sensor"
                assert np.array_equal(rgb[1::4,1::4],c[j])and np.array_equal(depth[1::4,1::4],z[j])
                yield observation(rgb,depth,K,t[j])
            return
        for i,(stamp,_,packet)in enumerate(clock):
            if role(i,40)!="query":
                continue
            assert i not in indices
            origin=anchor
            if mode=="rigid":
                origin=rigid
            elif mode=="previous":
                pos=int(np.searchsorted(available,i))-1
                if pos<0:
                    fallback.append(i)
                else:
                    origin=transforms[available[pos]]
            camera=origin@truth[stamp]if stamp in truth else np.full((4,4),np.nan)
            yield observation(*line(root,packet),camera)
    values=[]
    for mode in MODES:
        with patch.object(v8_panel,"probes",images):
            rows=v8_panel.score(s,fields)
        for r in rows:
            ref=prior[r["arm"]]
            if mode=="first":
                assert all(r[k]==int(ref[k])for k in ("valid","lost","views","sse","ok10","ok2","miss","close","distant"))
            if mode!="writing":
                assert all(r[k]==int(ref[k])for k in ("valid","lost","views"))
            else:
                assert r["lost"]==0 and r["views"]==meta["writes"]
            values.append(dict(camera=mode,**r))
        print(s,mode,len(rows),flush=True)
    save("transfer_pose_"+s,[dict(**stats,fallback=len(fallback))])
    save("transfer_read_"+s,values)


def queue():
    assert (ROOT/"receipts/transfer_score.exit").read_text().strip()=="0"
    tasks={s:(set(),"v8_camera_diagnostic",[s],[f"results/transfer_pose_{s}.csv",f"results/transfer_read_{s}.csv"])for s in SCENES}
    run("transfer_pose",tasks,3)
    for tag in ("transfer_pose","transfer_read"):
        save(tag,[row for s in SCENES for row in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        perform(sys.argv[1])
    else:
        queue()
