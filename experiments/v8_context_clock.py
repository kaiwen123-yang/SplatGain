"""Measure the entire process with support revision BEFORE colour fitting and angular completion."""
import fcntl
import json
import os
import sys
from unittest.mock import patch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments import v8_budget as raw,v8_color_clock as old
from experiments.v8_deployment import monitor

OUT=ROOT/"context_clock"
LIB=ROOT/"support_field/tangent.so"
REPS=tuple(range(8))
ORDER=("go","mass","vector","context","mild","lean")
CHANNELS={k:(1 if k=="lean"else 3)for k in ORDER if k!="go"}
STRENGTH={"mass":1.,"mild":.25,"context":0.,"lean":1.}
MODES={k:(160,16,8,"directional")for k in CHANNELS}
PERM=(ORDER,("lean","context","mass","go","vector","mild"),
      ("mild","vector","go","mass","lean","context"),("vector","mild","context","lean","mass","go"))


def rotation(j):
    i=j%4
    return TUM[i:]+TUM[:i],PERM[i]if j<4 else PERM[i][::-1]


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_context_clock","external",str(j)]
    with patch.object(old,"LEVELS",CHANNELS):
        cmd=old.request(j,name,order)
    if name in STRENGTH:
        cmd+=["--background","--strength",str(STRENGTH[name])]
        if STRENGTH[name]:
            cmd+=["--support",LIB,"--support-sha256",sha(LIB)]
    return cmd


def verify(j,name,order,info,energy):
    from splatgain import v8_radiance as radiance
    from splatgain.v8_context import split,SIZE
    base=radiance.unpack
    def extract(buf):
        if name not in STRENGTH:
            return base(buf)
        field,table=split(buf,"cpu")
        assert table.shape==(6144,3)
        return base(field)
    with patch.object(radiance,"unpack",extract),patch.object(old,"LEVELS",CHANNELS):
        rows=old.verify(j,name,order,info,energy)
    if name in STRENGTH:
        record=json.loads((raw.directory(j,name)/"session.json").read_text())
        assert record["strength"]==STRENGTH[name]and record["background_bytes"]==SIZE
        assert record["support_module"]==(sha(LIB)if STRENGTH[name]else None)
        for v,item in zip(rows,record["records"],strict=True):
            assert v["size"]==v["pre_bytes"]+49+3*CHANNELS[name]*v["points"]+SIZE
            assert item["max_error"]<=.001
            v["context_s"]=item["context_s"]
            assert 0.<v["context_s"]<v["extra_s"]
    else:
        for v in rows:
            v["context_s"]=0.
    return rows


def score(s,target="context_clock"):
    import torch
    from experiments import v8_panel
    from experiments.v3h_render import scene
    from experiments.v8_store import init
    from experiments.v8_radiance import layers,projected
    from experiments.v8_grade import join
    from splatgain.v8_context import split
    from splatgain.v8_unranged import angular,mass,apply
    init()
    with torch.inference_mode():
        entries=[v for v in v8_panel.maps(s,False)if v[0]in ("compact","separate")]
        for rec in read(OUT.parent/f"results/{target}.csv"):
            if rec["scene"]!=s:
                continue
            a,j=rec["arm"],rec["rep"]
            p=raw.path(int(j),a,int(rec["position"]),s)
            assert sha(p)==rec["map_id"]
            if a=="go":
                data=scene(p)
                flag="standard"
            else:
                buf=p.read_bytes()
                data,table=split(buf,"cuda") if a in STRENGTH else (buf,None)
                data=(layers(data),table)
                flag="ambient"
            entries.append((a+"_"+j,data,flag))
        orig=v8_panel.dot
        cache={}
        def evaluate(g,ctx,mode):
            if mode!="ambient":
                return orig(g,ctx,mode)
            K,V,c,_,_,_,_,lost=ctx
            pair,table=g
            x,y=projected(pair,V,K[0],*c.shape[1:3],lost)
            z,rgb=join(x,y,"mix_rgb")
            if table is not None:
                if cache.get("v")is not V:
                    cache.update(v=V,ids=angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640))
                t=mass(x,y)
                t[lost]=0.
                rgb=apply(rgb,t,cache["ids"],table)
            return z,(255.*rgb).clamp(0.,255.).byte()
        with patch.object(v8_panel,"dot",evaluate):
            records=v8_panel.score(s,entries)
        assert len(records)==len(ORDER)*len(REPS)+2
        v8_panel.validate(s,records)
        save(target+"_score_"+s,records)


def queue():
    old.binaries()
    for name in ("support_field","unranged","contrast_maps"):
        assert (ROOT/f"receipts/{name}.exit").read_text().strip()=="0"
    assert sha(LIB)==json.loads((LIB.parent/"module.json").read_text())["module"]
    assert sha(old.LIB)==json.loads((old.LIB.parent/"code.json").read_text())["binary"]
    assert not OUT.exists()
    for j in REPS:
        names=rotation(j)[1]
        assert sorted(names)==sorted(ORDER)and abs(names.index("go")-names.index("mass"))==1
        assert names[::-1]==rotation((j+4)%8)[1]
    jobs={"time":(set(),"v8_context_clock",["measure"],["results/context_clock.csv"])}
    for s in TUM:
        jobs[s]=({"time"},"v8_context_clock",["score",s],[f"results/context_clock_score_{s}.csv"])
    run("context_clock",jobs,4)
    save("context_clock_score",[r for s in TUM for r in read(ROOT/f"results/context_clock_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,ORDER=ORDER,MODES=MODES,REPS=REPS,RESULT="context_clock",
                        request=request,profile=monitor):
        if len(sys.argv)==1:
            queue()
        elif sys.argv[1]=="measure":
            base=raw.verify
            def dispatch(*args):
                with patch.object(raw,"verify",base):
                    return verify(*args)
            with patch.object(raw,"verify",dispatch),(ROOT/"log/meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure(rotation=rotation)
        elif sys.argv[1]=="external":
            j=int(sys.argv[2])
            raw.cold.OUT=OUT
            if j>=4:
                raw.cold.TUM=rotation(j)[0]
            raw.cold.worker("go",j)
        elif sys.argv[1]=="score":
            score(sys.argv[2])
        else:
            raise ValueError("unexpected context clock command")
