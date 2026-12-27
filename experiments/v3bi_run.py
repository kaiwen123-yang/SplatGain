"""Second transfer panel. Seal all 12 input cohorts before evaluating any of them."""
from statistics import mean
import json
import subprocess
import sys
import cv2
from experiments.v3bi_holdout import (LOCK,HOME,PUB,LOG,LOCAL,RUN,VIEWS,SEEDS,NATIVE,EQUAL,FROZEN,
    BRANCHES,METHODS,read,publish,digest,use,replay)
from experiments.v3aw_clock import command,BINARY,recipe,check_output
from experiments.v3ap_clock import PROGRAM,METHODS as ANALYTIC
from splatgain.v3x_compact import unpack

PANEL=tuple((s,m) for s in LOCK for m in VIEWS)
BASELINE=("compact",*NATIVE)
KEYS=("ok10_pct","ok2_pct","edge10_pct","miss_pct","mae_cm","close_pct","distant_pct","psnr","ssim","lpips",
      "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")
LOWER=("miss_pct","mae_cm","close_pct","distant_pct","lpips","r3_side_false_pct")


def context_for(s,mode):
    assert (s,mode) in PANEL
    r,=[q for q in read(PUB/"tracks.csv") if q["scene"]==s and q["mode"]==mode]
    return r,LOCAL/mode/"external"/s/"mav0",LOCAL/mode/"maps"/s


def ledger(s,mode,name):
    return LOG/f"{s}_{mode}_{name}.csv"


def emit(s,mode,name,rows):
    publish(LOG,s+"_"+mode+"_"+name,rows)


def item(s,mode,info,source,kind,*,variant,executable,points,model,bytes_,pose="",owner="",features="",
         action="",weights="",fraction=""):
    return dict(scene=s,mode=mode,arm=kind,writes=info["written"],planned=info["scheduled"],
       track=info["track"],sensor=info["sensor"],camera=digest(source/"gt_trajectory.csv"),
       variant=variant,origin=executable,points=int(points),model=model,bytes=int(bytes_),pose=pose,
       owner=owner,features=features,action=action,weights=weights,fraction=fraction)


def external(s,mode):
    meta,source,d=context_for(s,mode)
    assert int(meta["written"])>0
    with use():
        replay.external(s,mode)
    assert source.is_dir()


def native(s,mode):
    info,source,parent=context_for(s,mode)
    with use(),replay.cohort():
        video=replay.video_for(s)
        try:
            k=video.low_K
            cal=",".join(f"{d:.13f}" for d in (k[0,0],k[1,1],k[0,2],k[1,2]))
        finally:
            video.close()
        accepted=read(ledger(s,mode,"checked"))[-1]
        n=int(info["written"])
        rows=[]
        for arm in BASELINE:
            if arm in NATIVE and (n<2 or (arm!="ah4" and n<7)):
                continue
            d=parent/arm
            d.mkdir(exist_ok=True,parents=True)
            path=d/"field.sg16"
            if arm=="compact":
                spacing,steps,cfg,flat=ANALYTIC["compact"]
                args=[PROGRAM,"--input",source,"--out",path,"--stride",str(spacing),"--steps",str(steps),
                      "--visibility",cfg,"--consensus",flat]
            else:
                args=command(arm,source,d/"return")
            log=d/"output.json"
            if not log.exists():
                values=subprocess.check_output([*args,"--intrinsics",cal])
                log.with_suffix(".part").write_bytes(values)
                log.with_suffix(".part").replace(log)
            result=json.loads(log.read_text())
            extra={}
            if arm=="compact":
                assert digest(source/"gt_trajectory.csv")==result["camera_csv"]
                assert result["visibility_steps"]==6 and result["consensus_steps"]==3
            else:
                check_output(arm,result,d,dict(writes=n,sensor=info["sensor"]),source)
                assert digest(recipe(arm)[0])==result["model"]
                extra=dict(pose=result["pose_sha"],owner=result["owner"],features=result["source"],
                           action=result["action"],weights=result["weights"])
                if not path.exists():
                    path.symlink_to(d/"return/field.sg16")
                assert path.samefile(d/"return/field.sg16")
            assert digest(path)==result["map_id"] and result["sensor"]==info["sensor"]
            assert result["writes"]==n
            rows.append(item(s,mode,info,source,arm,variant="native",executable=digest(args[0]),
                          points=result["points"],model=result["map_id"],bytes_=path.stat().st_size,**extra))
            print(s,mode,arm,result["points"],flush=True)
        if int(accepted["accepted"]):
            f=replay.artifact(dict(scene=s,mode=mode,arm="go",variant=accepted["variant"]))
            assert digest(f)==accepted["sha"]
            rows.append(item(s,mode,info,source,"go",variant=accepted["variant"],executable=replay.PARAMS,
                  points=accepted["points"],model=accepted["sha"],bytes_=f.stat().st_size))
        emit(s,mode,"native",rows)


def exchange(s,mode):
    import torch
    from experiments.v3bd_eval import form,restore,previous,tensor_id,choose
    from experiments.v3bd_fit import KINDS
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.17)
    info,source,parent=context_for(s,mode)
    if int(info["written"])<2:
        emit(s,mode,"incomplete",[dict(scene=s,mode=mode,reason="fewer than two cameras")])
        return
    with use(),replay.cohort(),torch.no_grad():
        obs=replay.video_for(s)
        try:
            raw,ids,meta=replay.eth_data.source(obs,mode)
            assert len(ids)==int(info["written"]) and all(meta[k]==info[k] for k in ("track","sensor"))
            assert [int(r["filename"][:6]) for r in read(source/"rgb0/data.csv")]==ids
        finally:
            obs.close()
        src,b,x,forecast,_=form(previous.sensors(raw))
        stable=dict(owner=tensor_id(src.owner),features=tensor_id(x))
        result=[]
        joint=None
        for arm in (*FROZEN,*BRANCHES):
            d=parent/arm
            signature=""
            strength=""
            if arm in FROZEN:
                if arm=="predicted":
                    pose,u,t=choose(b,forecast,"adaptive")
                    strength=float(t)
                else:
                    pose,u=previous.decide(src,b,x,"base" if arm=="base" else "sequential",None)
            else:
                name,k=arm.rsplit("_",1)
                seed=int(k)
                if name=="prior_outside":
                    net,signature=previous.restore("joint",seed)
                    pose,u=previous.decide(src,b,x,"outside",net)
                else:
                    if name=="joint":
                        joint=restore("joint",seed)
                    net,signature=restore(name,seed) if name in KINDS and name!="joint" else joint
                    switch="none" if name in KINDS else name
                    with torch.autocast("cuda",torch.bfloat16):
                        pose,u,state=net(b,forecast,x,temperature=.4,hard=True,intervention=switch)
                    strength=float(state["fraction"])
                del net
            out=previous.finish(src,pose,u,raw,d)
            assert out["applied"]==out["optical_cameras"]
            assert out["map_id"]==digest(d/"field.sg16")
            result.append(item(s,mode,info,source,arm,variant="forecast",executable=out["surface_solver"],
                points=out["points"],model=out["map_id"],bytes_=out["bytes"],weights=signature,**stable,
                action=out["assignment"],pose=out["submitted"],fraction=strength))
            print(s,mode,arm,out["born"],flush=True)
        emit(s,mode,"exchange",result)


def panel():
    models,events,missing=[],[],[]
    with use(),replay.cohort():
        for s,mode in PANEL:
            incoming,d,p=context_for(s,mode)
            n=int(incoming["written"])
            trials=read(ledger(s,mode,"checked"))
            events+=trials
            maps=read(ledger(s,mode,"native"))
            if n>=2:
                maps+=read(ledger(s,mode,"exchange"))
            else:
                assert ledger(s,mode,"incomplete").is_file()
            by={r["arm"]:r for r in maps}
            assert len(by)==len(maps)
            for a in (*METHODS,"go"):
                if a not in by:
                    assert ((a=="go" and not int(trials[-1]["accepted"])) or
                            (a in NATIVE and (n<2 or (n<7 and a!="ah4"))) or
                            (a in (*FROZEN,*BRANCHES) and n<2))
                    missing.append(dict(scene=s,mode=mode,arm=a,writes=n,
                                  reason="external unaccepted" if a=="go" else "camera count"))
                    continue
                r=by[a]
                assert all(r[k]==incoming[k] for k in ("scene","mode","track","sensor"))
                assert r["writes"]==incoming["written"] and r["camera"]==digest(d/"gt_trajectory.csv")
                f=replay.artifact(r)
                assert r["model"]==digest(f) and f.stat().st_size==int(r["bytes"])
                if a!="go":
                    assert int(r["points"])==len(unpack(f.read_bytes()))
                if r["pose"]:
                    file=p/a/("return/poses.f32" if a in NATIVE else "updated.npy")
                    assert digest(file)==r["pose"]
                models.append(r)
            if n>=2:
                equal=[r for r in maps if r["variant"]=="forecast"]
                for key in ("owner","features","points","bytes"):
                    assert len({r[key] for r in equal})==1
                for seed in SEEDS:
                    assert len({by[a+"_"+str(seed)]["action"] for a in ("joint","stop","complete")})==1
        assert len(models)+len(missing)==492
        publish(PUB,"models",models)
        publish(PUB,"external",events)
        if missing:
            publish(PUB,"missing",missing)
        print("sealed",len(models),"unavailable",len(missing),flush=True)


def score(s,mode):
    assert (PUB/"models.csv").is_file()
    with use():
        replay.evaluate(s,mode)


def collect():
    scores=[]
    for s,mode in PANEL:
        block=read(ledger(s,mode,"scores"))
        assert len({r["queries"] for r in block})==1
        for q in block:
            assert q["table"]==digest(LOCAL/mode/"scores"/s/q["arm"]/"views.csv")
        scores+=block
    assert len(scores)==len(read(PUB/"models.csv"))
    table={(q["scene"],q["mode"],q["arm"]):q for q in scores}
    assert len(table)==len(scores)
    means,paired=[],[]
    names=(*BASELINE,*FROZEN,*EQUAL,"go")
    for mode in VIEWS:
        def blocks(a):
            return [a+"_"+str(k) for k in SEEDS] if a in EQUAL else [a]
        for arm in names:
            group=[r for r in scores if r["mode"]==mode and r["arm"] in blocks(arm)]
            if not group:
                continue
            row=dict(mode=mode,arm=arm,scenes=len({r["scene"] for r in group}),fields=len(group),
                     views=sum(int(r["views"]) for r in group))
            for key in (*KEYS,"bytes"):
                values=[float(r[key]) for r in group if r[key]]
                row[key]=mean(values) if values else ""
                row[key+"_n"]=len(values)
            means.append(row)
        for a,b in ([("au4",c) for c in ("compact","ah4","plain4","pool4","mute4","go")]+
                [("joint",c) for c in (*FROZEN,*EQUAL,"go") if c!="joint"]):
            for key in KEYS:
                values={}
                for s in LOCK:
                    A=blocks(a)
                    B=blocks(b)
                    diff=[]
                    for left,right in zip(A,B*len(A) if len(B)==1 else B,strict=True):
                        x=table.get((s,mode,left))
                        y=table.get((s,mode,right))
                        if x and y and x[key] and y[key]:
                            diff.append(float(x[key])-float(y[key]))
                    if len(diff)==len(A):
                        values[s]=diff
                if not values:
                    continue
                sign=-1 if key in LOWER else 1
                scene={k:mean(v) for k,v in values.items()}
                omitted=[mean(r for z,r in scene.items() if z!=c) for c in values] if len(values)>1 else []
                seed=[mean(q) for q in zip(*values.values(),strict=True)]
                paired.append(dict(mode=mode,method=a,control=b,metric=key,n=len(values),delta=mean(scene.values()),
                    wins=sum(v*sign>0. for v in scene.values()),min_omit=min(omitted,default=""),
                    max_omit=max(omitted,default=""),min_seed=min(seed),max_seed=max(seed),
                    **{s:scene.get(s,"") for s in LOCK}))
    publish(PUB,"scores",scores)
    publish(PUB,"summary",means)
    publish(PUB,"paired",paired)
    print("verified",len(scores),"fields",sum(int(q["views"]) for q in scores),"readouts",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task,*parts=sys.argv[1:]
    if task in ("panel","collect"):
        {"panel":panel,"collect":collect}[task]()
    else:
        assert tuple(parts) in PANEL
        {"external":external,"native":native,"exchange":exchange,"score":score}[task](*parts)
