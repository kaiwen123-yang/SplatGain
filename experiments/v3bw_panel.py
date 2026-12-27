"""The second ETH3D panel, secondary controls frozen before score access."""
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import os
import sys
import numpy as np
import cv2

from experiments import v3bi_holdout as input_set
from experiments.v3bi_run import PANEL,context_for,read,digest,publish,use,replay,SEEDS
from splatgain.v3bu_fragments import observe,choose,inject
from splatgain.v3bu_guard import incidence,repair
from splatgain.v3bv_liability import elongated,decision,combine,losses
from splatgain.v3bu_radius import patch as shrink
from splatgain.v3x_compact import HEADER,unpack

RUN=input_set.RUN
ROOT=RUN/"transfer_extra"
PUB=RUN/"results/v3bw"
LOCAL=ROOT/"replay"
LOG=ROOT/"receipts"
WEIGHTS=("joint","common","relative","origin","plain","pool","external","mute","optical")
GEOMETRY=("round_add","round_complete","line_add","line_paired","across_paired","round_paired")
NAMES=tuple(k+"_"+str(i) for i in SEEDS for k in WEIGHTS)+GEOMETRY
assert len(NAMES)==33


def prepare():
    LOG.mkdir(exist_ok=True,parents=True)
    PUB.mkdir(exist_ok=True,parents=True)
    before=read(input_set.PUB/"models.csv")
    for s,m in PANEL:
        p=LOCAL/m
        p.mkdir(exist_ok=True,parents=True)
        for tag in ("tracks","reports"):
            where=input_set.LOCAL/m/tag
            assert where.is_dir()
            if not (p/tag).exists():
                (p/tag).symlink_to(where,target_is_directory=True)
            assert (p/tag).samefile(where)
        x,source,d=context_for(s,m)
        if int(x["written"])>=7:
            q,=[t for t in before if t["scene"]==s and t["mode"]==m and t["arm"]=="au4"]
            assert q["model"]==digest(d/"au4/field.sg16") and q["pose"]==digest(d/"au4/return/poses.f32")
    print("checked sources",len(PANEL),flush=True)


def title(s,m,key):
    return LOG/(s+"_"+m+"_"+key+".csv")


def output(s,m,a):
    return LOCAL/m/"maps"/s/a


def metadata(info,name,model,*,pose,raw,weights="",slots="",candidates="",assignment="",support=""):
    path=output(info["scene"],info["mode"],name)/"field.sg16"
    assert digest(path)==model
    return dict(scene=info["scene"],mode=info["mode"],arm=name,sensor=info["sensor"],track=info["track"],
             writes=info["written"],planned=info["scheduled"],model=model,bytes=path.stat().st_size,
             points=len(unpack(path.read_bytes())),pose=pose,origin=raw,weights=weights,slots=slots,
             candidates=candidates,action=assignment,support=support,variant="secondary")


def decision_set(s,m,info,video):
    import torch
    from experiments import v3br_eval as experiment
    from experiments.v3bl_eval import old,form,packet,ray_table,restore,choose
    from splatgain.v3br_relative import alternatives
    torch.cuda.set_per_process_memory_fraction(.185)
    torch.set_num_threads(1)
    raw,ids,meta=replay.eth_data.source(video,m)
    assert len(ids)==int(info["written"]) and all(meta[k]==info[k] for k in ("track","sensor"))
    data=old.sensors(raw)
    with torch.no_grad():
        src=old.construct(data)
        item=old.example(data,source=src)
        b=old.Board(**item["board"])
        rays=packet(ray_table(item,data.depth.cpu().numpy().reshape(-1,120,160),workers=2),"cuda")
        c=form(data,src,b)
        x=item["features"]
        registry=experiment.basis.params()
        shared=dict(candidates=old.tensor_id(src.owner),support=old.tensor_id(c.direction))
        rows=[]
        for seed in SEEDS:
            net,weight=restore("joint",seed)
            torch.use_deterministic_algorithms(True)
            pose,u=choose("joint",seed,net,src,b,x,rays,c)
            same,check=choose("joint",seed,net,src,b,x,rays,c)
            assert torch.equal(check,u) and torch.equal(same,pose)
            views=alternatives(c,u)
            assert torch.equal(pose,views["joint"])
            for task in WEIGHTS:
                branch=task+"_"+str(seed)
                name=task if task in ("plain","pool","external","optical") else "joint"
                if task in views:
                    p,a,identity=views[task],u,weight
                else:
                    model,identity=restore(name,seed) if task!="mute" else (net,weight)
                    p,a=choose(task,seed,model,src,b,x,rays,c)
                    if task!="optical":
                        p=alternatives(c,a)["relative"]
                    del model
                assert identity==registry["v3bl",name,seed]
                d=output(s,m,branch)
                out=old.finish(src,p,a,raw,d)
                assert out["applied"]==out["optical_cameras"] and digest(d/"updated.npy")==out["submitted"]
                rows.append(metadata(info,branch,out["map_id"],pose=out["submitted"],raw=out["surface_solver"],
                                     weights=identity,assignment=out["assignment"],**shared))
                print(s,m,branch,out["born"],flush=True)
            torch.use_deterministic_algorithms(False)
            del net
    return rows


def edges(s,m,info,video):
    parent=input_set.LOCAL/m/"maps"/s/"au4"
    raw=(parent/"field.sg16").read_bytes()
    q,=[t for t in read(input_set.PUB/"models.csv") if t["arm"]=="au4" and t["scene"]==s and t["mode"]==m]
    assert q["model"]==sha256(raw).hexdigest() and q["pose"]==digest(parent/"return/poses.f32")
    T=np.fromfile(parent/"return/poses.f32","<f4").reshape(-1,4,4).astype("d")
    track,meta=replay.eth_data.track(video,m)
    assert len(track)==len(T)==int(info["written"]) and meta["sensor"]==info["sensor"]
    assert set(track).isdisjoint(video.queries)
    rgb,z=map(np.stack,zip(*(video.read(i) for i in track),strict=True))
    K=video.K
    obs=observe(z.astype("f")/5000.,K,T)
    box=np.array(HEADER.unpack_from(raw)[2:]).reshape(2,3)
    ok=((obs.xyz>=box[0])&(obs.xyz<=box[1])).all(1)
    inactive=np.flatnonzero(unpack(raw)[:,10]==0.)
    target,supported,count=choose(obs.select(ok),len(inactive))
    slots=inactive[:len(target)]
    placement=sha256(slots.tobytes()+target.xyz.tobytes()).hexdigest()
    additions=inject(raw,target,slots,T,rgb,1.25) if len(slots) else raw
    prepared={"round_add":additions}
    for shape in ("round","line","across"):
        if not len(slots):
            prepared[shape+"_paired"]=raw
            continue
        new=additions if shape=="round" else elongated(additions,target,slots,T,K,shape=="across")
        initial=unpack(new)
        test=incidence(initial,target,T,K,shape=video.shape)
        if shape=="round":
            prepared["round_complete"]=repair(raw,new,slots,test,T,K,"complete")[0]
        if shape=="line":
            prepared["line_add"]=new
        limits=test.limit.copy()
        limits[slots]=1.
        full=shrink(new,limits)
        budget=losses(initial,unpack(full),target,slots,test,T,K)
        ids,total,upper,scale=decision(budget,"paired")
        assert total<=upper+1.e-8 and budget.price[ids].sum()<=budget.budget+1.e-9
        prepared[shape+"_paired"]=combine(new,full,ids)
    results=[]
    for name in GEOMETRY:
        d=output(s,m,name)
        d.mkdir(parents=True,exist_ok=True)
        proposed=prepared[name] if len(slots) else raw
        assert len(proposed)==len(raw)
        if not len(slots):
            assert proposed==raw
        f=d/"field.sg16"
        f.write_bytes(proposed)
        results.append(metadata(info,name,digest(f),pose=q["pose"],raw=q["model"],slots=len(slots),
                    candidates=placement,support=supported))
    print(s,m,"admitted",len(slots),"eligible",count,flush=True)
    return results


def build(s,m):
    info,source,where=context_for(s,m)
    n=int(info["written"])
    if n<7:
        publish(LOG,s+"_"+m+"_missing",[dict(scene=s,mode=m,arm=k,writes=n,reason="six other cameras") for k in NAMES])
        return
    with use(),replay.cohort():
        video=replay.video_for(s)
        try:
            rows=decision_set(s,m,info,video)
            rows.extend(edges(s,m,info,video))
        finally:
            video.close()
    assert tuple(q["arm"] for q in rows)==NAMES
    publish(LOG,s+"_"+m+"_sealed",rows)


def close():
    registry=[]
    misses=[]
    for s,m in PANEL:
        info,src,d=context_for(s,m)
        if int(info["written"])<7:
            omitted=read(title(s,m,"missing"))
            assert len(omitted)==33
            misses+=omitted
            continue
        panel=read(title(s,m,"sealed"))
        ref={q["arm"]:q for q in panel}
        assert tuple(ref)==NAMES
        for q in panel:
            p=output(s,m,q["arm"])
            assert digest(p/"field.sg16")==q["model"]
            assert all(q[k]==info[k] for k in ("scene","mode","track","sensor"))
            if q["arm"] not in GEOMETRY:
                assert digest(p/"updated.npy")==q["pose"]
        for chunk in (panel[:-6],panel[-6:]):
            assert all(len({v[k] for v in chunk})==1 for k in ("candidates","points","support","bytes"))
        for seed in SEEDS:
            assert len({ref[k+"_"+str(seed)]["action"] for k in WEIGHTS[:4]})==1
        registry+=panel
    assert len(registry)+len(misses)==396
    publish(PUB,"models",registry)
    if misses:
        publish(PUB,"missing",misses)
    print("sealed",len(registry),"unavailable",len(misses),flush=True)


def score(s,m):
    assert (PUB/"models.csv").is_file()
    with use(),patch.multiple(replay,LOCAL=LOCAL,PUB=PUB,LOG=LOG):
        replay.evaluate(s,m)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    cmd,*args=sys.argv[1:]
    if cmd in ("prepare","close"):
        {"prepare":prepare,"close":close}[cmd]()
    else:
        assert tuple(args) in PANEL and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
        {"build":build,"score":score}[cmd](*args)
