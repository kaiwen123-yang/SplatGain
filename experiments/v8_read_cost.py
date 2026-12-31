"""Separate pre-built field reading from mapping. One RGB and metric-depth pair reaches the CPU per call."""
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import sys
import time

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v8_color_clock import REPS,ORDER,rotation,OUT as MAPS
from experiments.v8_deployment import monitor

HOME=ROOT/"reading"
CAMERAS=HOME/"cameras.npz"


def prepare():
    import numpy as np
    from experiments.v5_score import probes
    HOME.mkdir(exist_ok=False)
    arrays={}
    for s in TUM:
        frames=list(probes(s))
        t=np.stack([q[0] for q in frames])
        V=np.linalg.inv(t).astype("f")
        k=np.stack([q[3]for q in frames]).astype("f")
        k[:,:2,2]+=.5
        assert np.isfinite(V).all()and np.array_equal(k,np.broadcast_to(k[:1],k.shape))
        arrays[s+"_K"]=k
        arrays[s+"_V"]=V
    assert sum(len(v)for k,v in arrays.items() if k.endswith("_V"))==81
    np.savez(CAMERAS,**arrays)


def path(s,a,r):
    from experiments.v7_cycle import artifact
    folder=MAPS/str(r)/a
    return (artifact(folder/s,"go")if a=="go"else folder/f"{rotation(r)[0].index(s):04d}"/"field.bin")


def load(s,a,r):
    from experiments.v3h_render import scene
    from experiments.v8_radiance import layers
    from experiments.v8_store import gpu,parts
    f=path(s,a,r)
    if a=="go":
        return scene(f)
    data=f.read_bytes()
    if a=="odds":
        return tuple(gpu(v) for v in parts(data))
    return layers(data)


def render(g,a,k,v,placeholder,lost):
    from experiments.v8_radiance import draw
    from experiments.v8_panel import dot
    if a in ("go","odds"):
        z,rgb=dot(g,(k,v,placeholder,None,None,None,None,lost),"mix_rgb")
    else:
        z,color=draw(g,v,k[0],480,640,lost)
        rgb=(255.*color).clamp(0.,255.).byte()
    return rgb.contiguous().cpu().numpy(),z.float().contiguous().cpu().numpy()


def observe(a,r,checks=False):
    import torch
    import numpy as np
    from experiments.v8_store import init,gpu
    from experiments.v5_score import probes
    init()
    start=time.perf_counter()
    rows=[]
    with torch.inference_mode(),np.load(CAMERAS,allow_pickle=False) as archive:
        empty=torch.empty((1,480,640,0),device="cuda")
        lost=torch.zeros(1,dtype=torch.bool,device="cuda")
        for s in rotation(r)[0]:
            K=gpu(archive[s+"_K"])
            V=gpu(archive[s+"_V"])
            frames=list(probes(s))if checks else None
            torch.cuda.synchronize()
            tic=time.perf_counter()
            g=load(s,a,r)
            torch.cuda.synchronize()
            load_s=time.perf_counter()-tic
            rec=dict(scene=s,rep=r,arm=a,views=len(V),read_s=load_s)
            stamp=None
            for stage in (("verify",)if checks else ("first","repeat")):
                digest=sha256()
                latency=[]
                correct=fine=valid=sse=0
                for i in range(len(V)):
                    k,v=K[i:i+1],V[i:i+1]
                    before=time.perf_counter_ns()
                    rgb,z=render(g,a,k,v,empty,lost)
                    elapsed=time.perf_counter_ns()-before
                    latency.append(elapsed)
                    if stamp is None:
                        stamp=time.perf_counter()-start
                    digest.update(rgb)
                    digest.update(z)
                    if checks:
                        _,target,depth,_,evidence,_,_=frames[i]
                        ok=evidence[0]
                        err=np.abs(z[0].astype("d")-depth)
                        correct+=int(((err<=.10)&(z[0]>0.)&ok).sum())
                        fine+=int(((err<=.02)&(z[0]>0.)&ok).sum())
                        valid+=int(ok.sum())
                        sse+=int(np.square(rgb[0].astype("i")-target).sum(dtype=np.int64))
                if stage=="repeat":
                    assert rec["signature"]==digest.hexdigest()
                rec["signature"]=digest.hexdigest()
                rec[stage]=latency
                if checks:
                    rec.update(valid=valid,ok10=correct,ok2=fine,sse=sse)
            rec.update(first_delivered=stamp,field=sha(path(s,a,r)))
            rows.append(rec)
            del g
    return rows


def job(a,r):
    data=observe(a,r)
    atomic(HOME/f"{r}_{a}.json",data)


def benchmark():
    import pynvml as nv
    from experiments.v8_overview import digest
    nv.nvmlInit()
    raw=[]
    calls=[]
    known={(r["scene"],r["arm"],int(r["rep"])):r for r in read(ROOT/"results/color_clock.csv")}
    try:
        card=nv.nvmlDeviceGetHandleByIndex(0)
        for r in REPS:
            order,methods=rotation(r)
            for a in methods:
                print("read start",a,r,flush=True)
                label=f"{r}_{a}"
                rec=HOME/(label+".json")
                assert not rec.exists()
                info=monitor([sys.executable,"-B","-m","experiments.v8_read_cost","one",a,str(r)],
                              HOME/(label+".log"),nv,card)
                records=json.loads(rec.read_text())
                assert tuple(q["scene"] for q in records)==order
                for v in records:
                    s=v["scene"]
                    assert v["field"]==known[s,a,r]["map_id"]==digest(path(s,a,r))
                    for phase in ("first","repeat"):
                        latency=v[phase]
                        assert len(latency)==v["views"] and all(t>0 for t in latency)
                        calls.extend(dict(scene=s,arm=a,rep=r,phase=phase,index=i,ns=val)
                                     for i,val in enumerate(latency))
                    raw.append(dict(arm=a,rep=r,scene=s,position=order.index(s),views=v["views"],
                         read_s=v["read_s"],first_delivered=v["first_delivered"],**info))
                print("read verified",a,r,info["process_s"],info["foreign"],info["unknown"],flush=True)
    finally:
        nv.nvmlShutdown()
    save("read_process",raw)
    save("read_calls",calls)


def validate(a):
    expected={(r["scene"],r["arm"]):r for r in read(ROOT/"results/color_clock_score.csv")}
    results=[]
    for r in REPS:
        ref=json.loads((HOME/f"{r}_{a}.json").read_text())
        for u,v in zip(observe(a,r,checks=True),ref,strict=True):
            for k in ("scene","views","arm","rep","signature","field"):
                assert u[k]==v[k]
            g=expected[u["scene"],a+"_"+str(r)]
            assert int(g["views"])==u["views"]and int(g["valid"])==u["valid"]
            results.append(dict(scene=u["scene"],arm=a,rep=r,views=u["views"],identical=1,
                **{k:u[k]for k in ("valid","ok10","ok2","sse")},
                **{k+"_difference":int(u[k])-int(g[k])for k in ("ok10","ok2","sse")}))
    save("read_verified_"+a,results)


def queue():
    assert (ROOT/"receipts/color_clock.exit").read_text().strip()=="0"
    jobs={"cameras":(set(),"v8_read_cost",["prepare"],["reading/cameras.npz"])}
    # Subprocess stdout is normally empty. The structured records carry the actual timing.
    output=[f"reading/{r}_{a}.json" for r in REPS for a in ORDER]
    jobs["clock"]=({"cameras"},"v8_read_cost",["clock"],output+["results/read_process.csv","results/read_calls.csv"])
    jobs.update({a:({"clock"},"v8_read_cost",["audit",a],[f"results/read_verified_{a}.csv"])for a in ORDER})
    run("read_cost",jobs,3)
    save("read_verified",[q for a in ORDER for q in read(ROOT/f"results/read_verified_{a}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    a=sys.argv[1:]
    if not a:
        queue()
    elif a==["prepare"]:
        prepare()
    elif a==["clock"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            benchmark()
    elif a[0]=="one"and a[1]in ORDER and int(a[2])in REPS:
        job(a[1],int(a[2]))
    elif a[0]=="audit"and a[1]in ORDER:
        validate(a[1])
    else:
        raise ValueError("invalid read timing command")
