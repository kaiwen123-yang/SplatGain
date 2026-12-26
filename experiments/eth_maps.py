"""Build and reread from scratch on two externally defined camera clocks per ETH3D sequence."""
from pathlib import Path
from hashlib import sha256
import os
import sys
from statistics import mean
import torch
import numpy as np
import cv2
import gsplat
from experiments.eth_data import Video,VIEWS,FILES,ROOT,PUB,source,queries,track,read,publish,digest
from experiments.eth_retry import folder
from experiments.v3x_compare import encode,refine,metric,SUMMARY
from experiments.v3w_quality import planes,fill,summary,ssim,compare
from experiments.v3w_learn import restore,KINDS,SEEDS
from experiments.v3h_render import scene as load_go
from splatgain.v3x_compact import unpack
from splatgain.v3x_map import sensors,filtration
from splatgain.v3w_field import admission,make

ARMS = ("direct",)+tuple(f"{k}_{s}" for s in SEEDS for k in KINDS)
STRIDE = 3


def stable(t):
    return sha256(t.cpu().numpy().tobytes()).hexdigest()


def build(video,mode):
    s = video.name
    raw,keys,info = source(video,mode)
    data = sensors(raw)
    ii = torch.arange(len(data.T),device="cuda")
    index,ok = admission(ii,STRIDE)
    ok &= data.valid.gather(1,index)
    sites = (index+19200*ii[:,None])[ok]
    identity = stable(sites)
    with torch.no_grad():
        direct,stats = make(data,None,stride=STRIDE,batch=6)
        assert len(sites)==len(direct)
        w = filtration(data,direct,stats[:,6].long().cpu().numpy(),STRIDE)
        fingerprint = stable(w)
    for arm in ARMS:
        dst = ROOT/mode/f"maps/{s}/{arm}"
        if (dst/"receipt.csv").exists():
            receipt, = read(dst/"receipt.csv")
            assert receipt["sha"]==digest(dst/"field.sg16") and receipt["track"]==info["track"]
            assert receipt["sites"]==identity and receipt["sensor"]==info["sensor"]
            assert receipt["fixed"]==fingerprint
            continue
        weights = "analytic"
        with torch.no_grad():
            if arm=="direct":
                g = direct.clone()
            else:
                name,k = arm.rsplit("_",1)
                net,stamp = restore(name,int(k))
                weights = stamp["filesha"]
                g,other = make(data,net,stride=STRIDE,batch=6)
                assert torch.equal(stats[:,6],other[:,6])
                del net
            g[:,7:11] *= w
        out,trace = refine(g,data,steps=3,mode="uniform",robust_scale=None)
        sha,size = encode(out,dst)
        assert torch.equal(g[:,:11],out[:,:11]) and size==72+16*len(sites)
        record = dict(scene=s,mode=mode,arm=arm,weights=weights,track=info["track"],sensor=info["sensor"],
                     writes=len(keys),points=len(g),fixed=fingerprint,sites=identity,sha=sha,bytes=size,
                     initial=trace[0]["objective"],final=trace[-1]["objective"])
        publish(dst,"receipt",[record])
        print("sealed",mode,s,arm,len(g),flush=True)


def measured(depth):
    if depth.dtype!=np.uint16 or depth.ndim!=2:
        raise ValueError("bad ETH3D raw depth")
    valid = (depth>=1500)&(depth<=40000)
    z = depth.astype(np.float64)/5000.
    edge = np.zeros_like(valid)
    for a,b in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
        jump = valid[a]&valid[b]&(np.abs(depth[a].astype(int)-depth[b])>500)
        edge[a] |= jump
        edge[b] |= jump
    return valid,z[valid],edge[valid]


def draw(cloud,T,K,shape):
    h,w = shape
    matrix = K.copy()
    matrix[:2,2] += .5
    intrinsic = torch.as_tensor(matrix,dtype=torch.float32,device="cuda")[None]
    V = torch.as_tensor(np.linalg.inv(T),dtype=torch.float32,device="cuda")[None]
    image,a,_ = gsplat.rasterization(*cloud[:5],V,intrinsic,w,h,packed=False,eps2d=.09,near_plane=.05,
                    render_mode="RGB+ED",sh_degree=cloud[5],backgrounds=V.new_full((1,3),.05))
    rgb = (image[0,:,:,:3]*255.).clamp(0.,255.).byte().cpu().numpy()
    z = torch.where(a[0,:,:,0]>=.5,image[0,:,:,3],0.).cpu().numpy()
    assert np.isfinite(z).all()
    return rgb,z


def load_fields(video,mode):
    s = video.name
    _,meta = track(video,mode)
    d = ROOT/mode/"maps"/s
    data = []
    rec = []
    for arm in ARMS:
        path = d/arm/"field.sg16"
        info, = read(d/arm/"receipt.csv")
        assert info["track"]==meta["track"] and info["sensor"]==meta["sensor"]
        assert digest(path)==info["sha"] and int(info["bytes"])==path.stat().st_size
        data.append((arm,"internal",path,info["sha"],int(info["points"])))
        rec.append(info)
    assert all(len({q[k] for q in rec})==1 for k in ("track","sensor","sites","fixed","points","bytes"))
    trials = read(PUB/(s+"_"+mode+"_attempts.csv"))
    trial = trials[-1]
    if int(trial["accepted"]):
        assert sum(int(r["accepted"]) for r in trials)==1
        source = folder(mode,trial["variant"])/"external"/s
        info, = read(source/"verified.csv")
        assert info["track"]==meta["track"] and info["sensor"]==meta["sensor"]
        assert int(info["writes"])==int(meta["written"])
        ply, = (source/"goRun/gs/merged").glob("*/point_cloud.ply")
        assert digest(ply)==info["sha"]==trial["sha"]
        data.append(("go",trial["variant"],ply,info["sha"],int(info["points"])))
    publish(PUB,s+"_"+mode+"_models",rec)
    return data,meta


@torch.inference_mode()
def score(video,mode):
    scene = video.name
    output = ROOT/mode/"scores"/scene
    data,meta = load_fields(video,mode)
    order = list(queries(video,mode))
    keep = [(i,q) for i,q in order if q is not None]
    assert keep and len(order)==int(meta["queries"])
    test = sha256()
    for i,(T,c,z) in keep:
        test.update(np.int64(i).tobytes()+T.tobytes()+c.tobytes()+z.tobytes())
    checks = test.hexdigest()
    results = []
    net = metric()
    for arm,family,path,sha,n in data:
        loc = output/arm
        loc.mkdir(exist_ok=True,parents=True)
        if not (loc/"summary.csv").exists():
            g = load_go(path) if arm=="go" else planes(torch.as_tensor(unpack(path.read_bytes()),device="cuda"))
            assert len(g[0])==n
            rows,batch = [],[]
            for i,(T,c,z) in keep:
                rgb,depth = draw(g,T,video.K,z.shape)
                m = compare(measured(z),depth,depth)[0]["sg"]
                rows.append(dict(index=i,**m,channels=c.size,sse=int(np.square(rgb.astype("i4")-c).sum(dtype="i8")),
                           ssim=ssim(c.astype("f")/255.,rgb.astype("f")/255.)))
                batch.append((c,rgb))
                if len(batch)==4:
                    fill(net,batch,rows)
            if batch:
                fill(net,batch,rows)
            publish(loc,"views",rows)
            record = dict(scene=scene,mode=mode,arm=arm,condition=family,track=meta["track"],sensor=meta["sensor"],
                      written=meta["written"],planned=meta["scheduled"],missing_writes=meta["missing"],
                      planned_queries=len(order),missing_ref=len(order)-len(keep),points=n,
                      bytes=path.stat().st_size,model=sha,queries=checks,table=digest(loc/"views.csv"),**summary(rows))
            publish(loc,"summary",[record])
            print(scene,mode,arm,family,record["ok10_pct"],record["mae_cm"],record["ssim"],flush=True)
            del g
        r, = read(loc/"summary.csv")
        assert r["model"]==sha and digest(loc/"views.csv")==r["table"] and r["queries"]==checks
        assert int(r["views"])==len(keep) and r["condition"]==family
        results.append(r)
    assert len({x["valid"] for x in results})==1
    publish(PUB,scene+"_"+mode+"_quality",results)


def measure_mean(records,key):
    """A scene with no measured edge support has an undefined edge accuracy."""
    part = [x[key] for x in records]
    if key=="edge10_pct" and all(v=="" for v in part):
        return ""
    if not part or any(v=="" or not np.isfinite(float(v)) for v in part):
        raise ValueError(("inconsistent or missing metric",key))
    return mean(float(v) for v in part)


def collect():
    output = []
    for mode in VIEWS:
        for s in FILES:
            rows = read(PUB/f"{s}_{mode}_quality.csv")
            for a in ("direct",*KINDS,"go"):
                q = [r for r in rows if r["arm"].split("_")[0]==a]
                if a=="go" and not q:
                    trial = read(PUB/f"{s}_{mode}_attempts.csv")[-1]
                    assert int(trial["accepted"])==0
                    continue
                assert len(q)==(3 if a in KINDS else 1)
                r = q[0]
                output.append(dict(scene=s,mode=mode,arm=a,config=r["condition"],seeds=len(q),
                           **{k:r[k] for k in ("written","planned","missing_writes","views","missing_ref","valid")},
                           **{k:measure_mean(q,k) for k in (*SUMMARY,"bytes")}))
    publish(PUB,"summary",output)
    print("verified",len(output),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.085)
    if sys.argv[1]=="collect":
        collect()
    else:
        s,mode = sys.argv[1:3]
        v = Video(s)
        try:
            if sys.argv[3]=="build":
                build(v,mode)
            elif sys.argv[3]=="score":
                score(v,mode)
            else:
                raise ValueError("unknown command")
        finally:
            v.close()
