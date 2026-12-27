"""Time-ordered test of a single camera decision for every old and new source.

Prediction receives only the sealed sensor problem. The readout entry point
is separate and checks the entire map manifest before examining any query.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys
import cv2
import numpy as np
import torch
from experiments.v3ba_cases import (PANEL,OUT,ROOT,GIVEN,POSES,RUN,closed_problem,signature,
                                     digest,read,publish,lib)
from experiments.v3ba_fit import PLAN,KINDS,SEEDS,restore,TEMPERATURES
from experiments.v3al_motion import TRIALS
from splatgain.v3ba_revision import SWITCHES,decide,physical
from splatgain.v3ba_scene import apply,screening
from splatgain.v3x_compact import pack
from splatgain.v3ba_commit import alter,alpha,splice,SWAPS

BASE=("old","union","checked_repair")
OTHER=("cam1","cam2","cam3","cam4","clear","physical","physical0","physical_pose")
SHARED=("fixed","keep","no_birth","pose","mask","full_birth","retire","admit")
MODES=(*KINDS,*SWITCHES,*SHARED)
ARMS=(*BASE,*OTHER,*(f"{a}_{s}" for s in SEEDS for a in MODES))
assert len(ARMS)==len(set(ARMS))
FIELDS=ROOT/"maps"
STORE=ROOT/"decisions"


def packet(name,device):
    assert name in PANEL
    directory=ROOT/"cases"/name
    rows=read(directory/"receipt.csv")
    source=directory/"inputs.npz"
    seal=digest(source)
    assert len(rows)==5 and all(r["inputs"]==seal and r["code"]==signature() for r in rows)
    with np.load(source,allow_pickle=False) as dat:
        assert set(dat.files)=={"cameras","features","mass","score"}
        info=[torch.from_numpy(dat[k]).to(device) for k in ("features","score","mass")]
    return info,seal


def path_for(name,kind,seed):
    if (kind,seed) not in PLAN or name not in PANEL:
        raise ValueError("unregistered fit or condition")
    return STORE/name/f"{kind}_{seed}"


def chosen(p,mass,*,fixed=False,uncoupled=False):
    pose,y=decide(p,mass,uncoupled=uncoupled)
    if fixed:
        pose=pose.new_zeros(())
        y=torch.where(mass>0,p.local[0].argmax(-1),torch.ones_like(y))
    i=int(pose.item())
    dist=p.pose.exp().cpu().numpy().astype("d")
    return i,y.cpu().numpy().astype("u1"),dist


def nominate(model,data,*,mode):
    intervention="none" if mode=="fixed" else mode
    with torch.autocast(data[0].device.type,torch.bfloat16,enabled=data[0].is_cuda):
        p,initial=model(*data,temperature=TEMPERATURES[-1],switch=intervention)
    return (*chosen(p,data[2],fixed=mode=="fixed",uncoupled=mode=="uncoupled"),
            int(initial.pose.argmax().item()))


def write_array(p,**fields):
    with p.with_suffix(".part").open("wb") as out:
        np.savez(out,**fields)
    p.with_suffix(".part").replace(p)


@torch.inference_mode()
def predict(kind,seed):
    model,r=restore(kind,seed,"cuda")
    modes=("none",*SWITCHES,"fixed") if kind=="joint" else ("none",)
    records=[]
    for name in PANEL:
        data,h=packet(name,"cuda")
        d=path_for(name,kind,seed)
        d.mkdir(parents=True,exist_ok=True)
        for mode in modes:
            arm=(kind if mode=="none" else mode)+f"_{seed}"
            i,y,prob,k=nominate(model,data,mode=mode)
            assert np.isclose(prob.sum(),1.) and y.shape==tuple(data[2].shape)
            path=d/(arm+".npz")
            write_array(path,pose=i,y=y,dist=prob,first=k)
            records.append(dict(test=name,arm=arm,kind=kind,seed=seed,final=r["final"],input=h,
                        prediction=digest(path),code=digest(Path(__file__)),selected=i,first=k))
    publish(STORE,f"{kind}_{seed}",records)
    print("complete",kind,seed,len(records),flush=True)


def seal():
    by_name={t:[] for t in PANEL}
    models=read(OUT/"models.csv")
    assert len(models)==len(PLAN)
    for k,s in PLAN:
        model,=[r for r in models if (r["kind"],int(r["seed"]))==(k,s)]
        manifest=read(STORE/f"{k}_{s}.csv")
        for name in PANEL:
            items=[r for r in manifest if r["test"]==name]
            want=[k,*SWITCHES,"fixed"] if k=="joint" else [k]
            assert [r["arm"] for r in items]==[f"{a}_{s}" for a in want]
            d=path_for(name,k,s)
            for r in items:
                assert r["code"]==digest(Path(__file__)) and r["final"]==model["final"]
                assert r["input"]==digest(ROOT/"cases"/name/"inputs.npz")
                assert r["prediction"]==digest(d/(r["arm"]+".npz"))
            by_name[name].extend(items)
    for name,block in by_name.items():
        publish(STORE/name,"all",block)
    publish(OUT,"predictions",sum(by_name.values(),[]))


def inferred(name):
    block=read(STORE/name/"all.csv")
    result={}
    for r in block:
        path=path_for(name,r["kind"],int(r["seed"]))/(r["arm"]+".npz")
        assert digest(path)==r["prediction"] and r["test"]==name
        with np.load(path,allow_pickle=False) as dat:
            i=int(dat["pose"])
            dist=dat["dist"]
            assert i==int(r["selected"]) and int(dat["first"])==int(r["first"])
            assert 0<=i<5 and np.all(np.isfinite(dist)) and np.isclose(dist.sum(),1.)
            assert r["arm"].startswith("fixed_") or i==int(dist.argmax())
            result[r["arm"]]=(i,dat["y"],dist)
    assert set(result)=={f"{a}_{s}" for a in (*KINDS,*SWITCHES,"fixed") for s in SEEDS}
    return result


def existing(a,b):
    if not a.exists() and not a.is_symlink():
        a.symlink_to(b.resolve(strict=True))
    assert a.is_symlink() and a.samefile(b)


def build(name,*,dry=False):
    src,poses,tags,depth,parent=closed_problem(name)
    data,_=packet(name,"cpu")
    with np.load(ROOT/"cases"/name/"inputs.npz",allow_pickle=False) as p:
        assert np.array_equal(p["cameras"],poses)
    original=GIVEN/name/"union.sg16"
    blob=original.read_bytes()
    assert sha256(blob).hexdigest()==parent and np.all(alpha(blob)>0)
    q=physical(*data[1:])
    i,y,p=chosen(q,data[2])
    n=len(y)
    one=np.ones(n,"u1")
    actions={"clear":(0,3*one,None),"physical":(i,y,p),"physical0":chosen(q,data[2],fixed=True),
             "physical_pose":(i,one,p),**{f"cam{j}":(j,one,None) for j in range(1,5)}}
    if not dry:
        actions.update(inferred(name))
    source_meta=read(ROOT/"cases"/name/"receipt.csv")
    refs=read(POSES/name/"maps.csv")
    pool={}
    table={}
    d=FIELDS/name
    if not dry:
        d.mkdir(parents=True,exist_ok=True)
        existing(d/"inputs.csv",GIVEN/name/"inputs.csv")
        existing(d/"cameras.npz",ROOT/"cases"/name/"inputs.npz")

    def commit(a,b,j,Y=None,dist=None,path=None,retired=None,admitted=None):
        assert len(b)==len(blob) and a not in table
        key=sha256(b).hexdigest()
        other=pool.get(key,a)
        file=d/(a+".sg16")
        if not dry:
            if path is not None:
                existing(file,path)
            elif other!=a:
                existing(file,d/(other+".sg16"))
            elif not file.exists():
                file.with_suffix(".pending").write_bytes(b)
                file.with_suffix(".pending").replace(file)
            assert file.read_bytes()==b
        pool.setdefault(key,a)
        old=alpha(b)[:src.old]
        late=alpha(b)[src.old:]
        off=int((old==0).sum())
        on=int((late>0).sum())
        if retired is not None:
            assert (off,on)==(retired,admitted)
        row=source_meta[j] if j is not None else None
        desc=dict(test=name,arm=a,bytes=len(b),sha=key,copy_of=other,parent=parent,
                  camera=tags[j] if row else "",hypothesis=j if row else "",
                  pose=row["pose"] if row else "",shift_mm=row["shift_mm"] if row else "",
                  old=src.old,new=len(src.g)-src.old,retired=off,admitted=on,
                  alpha_old=sha256(old.tobytes()).hexdigest(),alpha_new=sha256(late.tobytes()).hexdigest(),
                  choice=sha256(Y.tobytes()).hexdigest() if Y is not None else "",
                  confidence=float(dist[j]) if dist is not None else "")
        desc.update({f"prob{k}":float(dist[k]) if dist is not None else "" for k in range(5)})
        desc.update({f"sites{k}":int((Y==k).sum()) if Y is not None else "" for k in range(4)})
        table[a]=desc

    for a in BASE:
        path=POSES/name/(a+".sg16")
        r,=[r for r in refs if r["arm"]==a]
        assert r["sha"]==digest(path)
        commit(a,path.read_bytes(),0 if a!="checked_repair" else None,path=path)
    assert table["union"]["sha"]==parent
    assert table["old"]["admitted"]==0 and table["old"]["retired"]==0
    base_alpha=alpha(blob)
    for j,T in enumerate(poses):
        g=src.move(T)
        raw=blob if np.array_equal(T,src.cameras) else pack(g)
        assert np.array_equal(alpha(raw),base_alpha)
        loc,active,counts=screening(lib,src,g,T,depth,threads=1)
        meta=source_meta[j]
        assert np.array_equal([int(meta[k]) for k in ("eligible","clear","support")],
                              [active.sum(),counts[:,0].sum(),counts[:,1].sum()])
        for arm,(h,Y,dist) in actions.items():
            if h!=j:
                continue
            field,stats=apply(src,g,loc,active,Y)
            peak=np.rint(field[:,10]*255).astype("u1")
            delivered=alter(raw,peak)
            commit(arm,delivered,h,Y,dist,retired=stats["retired"],admitted=stats["admitted"])
            if arm.startswith("joint_"):
                seed=arm.split("_")[-1]
                for code,control in SWAPS.items():
                    other=splice(blob,raw,peak,src.old,code)
                    if control=="union":
                        assert other==blob
                    elif control=="joint":
                        assert other==delivered
                    else:
                        commit(control+"_"+seed,other,h if code[0] else 0,Y,dist)
                decline=peak.copy()
                decline[src.old:]=0
                commit("no_birth_"+seed,alter(raw,decline),h,Y,dist)
    order=(*BASE,*OTHER) if dry else ARMS
    assert set(order)==set(table)
    if not dry:
        publish(d,"maps",[table[k] for k in order])
    print("checked" if dry else "sealed",name,len(order),len(pool),tags[i],flush=True)


def panel():
    all_maps=[]
    for name in PANEL:
        d=FIELDS/name
        records=read(d/"maps.csv")
        assert [q["arm"] for q in records]==list(ARMS)
        m={}
        for row in records:
            a=row["arm"]
            src=d/(a+".sg16")
            assert row["test"]==name and digest(src)==row["sha"]
            assert row["copy_of"]==m.setdefault(row["sha"],a) or (
                      d/(row["copy_of"]+".sg16")).samefile(src)
        all_maps+=records
    publish(OUT,"maps",all_maps)
    print("maps",len(all_maps),"distinct within condition",
          len({(q["test"],q["sha"]) for q in all_maps}),flush=True)


@contextmanager
def replay():
    from experiments import v3al_score as ref
    with patch.multiple(ref,ROOT=FIELDS,ARM=ARMS,OUT=OUT,panel=panel):
        yield ref


def score(name):
    assert (OUT/"maps.csv").exists()
    d=FIELDS/name
    rows=[q for q in read(OUT/"maps.csv") if q["test"]==name]
    assert rows==read(d/"maps.csv")
    unique=[r for r in rows if r["arm"]==r["copy_of"]]
    assert unique[0]["arm"]=="old" and len({q["sha"] for q in rows})==len(unique)
    with replay() as ref:
        # Avoid rerendering byte-identical maps. Each reuse is recorded.
        def subset(file):
            return unique if file==d/"maps.csv" else read(file)
        with patch.multiple(ref,ARM=tuple(q["arm"] for q in unique),read=subset):
            if name in TRIALS:
                ref.evaluate(name,ref.synthetic_queries(name))
            else:
                with ref.scope():
                    video=ref.Video(ref.REAL)
                    try:
                        ref.evaluate(name,ref.real_queries(video,name))
                    finally:
                        video.close()
    receipt={q["arm"]:q for q in read(d/"readback.csv")}
    merged=[]
    for item in rows:
        original,a=item["copy_of"],item["arm"]
        ref=receipt[original]
        path=d/(a+"_views.csv")
        if original!=a:
            assert digest(d/(original+".sg16"))==item["sha"]
            existing(path,d/(original+"_views.csv"))
        assert digest(path)==ref["table"]
        merged.append({**ref,"arm":a})
    publish(d,"readback",merged)
    publish(d,"complete",[dict(test=name,manifest=digest(d/"maps.csv"),table=digest(d/"readback.csv"))])


def collect():
    with replay() as ref:
        ref.collect()
    old={(q["test"],q["arm"]):q for q in read(RUN/"results/v3ao/cases.csv")}
    clocks={q["test"]:q["queries"] for q in read(RUN/"results/v3ao/readback.csv")}
    n=0
    for r in read(OUT/"readback.csv"):
        assert r["queries"]==clocks[r["test"]]
    for r in read(OUT/"cases.csv"):
        if r["arm"] not in BASE:
            continue
        q=old[r["test"],r["arm"]]
        assert all(r[k]==q[k] for k in ("valid","views","ok10_pct","gained","harmed","net","psnr"))
        n+=1
    assert n==len(BASE)*len(PANEL)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    task,*args=sys.argv[1:]
    if task in ("score","predict"):
        torch.cuda.set_per_process_memory_fraction(.075)
    if task in ("panel","seal","collect"):
        {"panel":panel,"seal":seal,"collect":collect}[task]()
    elif task=="predict":
        predict(args[0],int(args[1]))
    else:
        name,=args
        assert name in PANEL
        if task=="score":
            score(name)
        elif task in ("build","dry"):
            build(name,dry=task=="dry")
        else:
            raise ValueError(task)
