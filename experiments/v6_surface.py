"""Paired visibility-budget experiments on two independently frozen initializations."""
import json
import sys
import os
import numpy as np
import torch
from unittest.mock import patch
from experiments import v5_score as evaluation,v4_controls as controls,v5_fit as fit
from experiments.v5_data import ROOT,DEV,PRIVATE,BANK,sha,run,atomic
from experiments.v4_sources import read,preload
from experiments.v5_delivery import predict
from experiments.v5_packets import inputs
from experiments.v5_recheck import reference
from experiments.v6_main import setup
from experiments.v6_data import packet,prepare
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import encode,decode
from splatgain.v6_budget import budget,evidence,decide

FAMILIES=("direct","prior")
ARMS=("analytic","raw","cut","even","rotate","strong","fade","keep","all","safe",
      "locked","select","poolraw","poolselect","meanraw","meanselect")


def home(mode):
    assert mode in FAMILIES
    return ROOT/"surface"/mode


def source(s,mode):
    c,z,K,T,base=inputs(BANK/s)
    origin=reference(s,mode)
    if mode=="direct":
        b=packet(s)
    else:
        base=unpack(origin.read_bytes())
        T=np.fromfile(origin.parent/"poses.f32","<f4").reshape(-1,4,4).astype("d")
        b=prepare(c,z,K,T,base)
    old=torch.tensor(base,device="cuda")
    assert torch.equal(b["field"],old)
    return b,old,z,K,T,origin


@torch.inference_mode()
def build(s,mode):
    preload()
    torch.cuda.set_per_process_memory_fraction(.15)
    d=home(mode)/"maps"/s
    d.mkdir(exist_ok=True,parents=True)
    b,old,z,K,T,origin=source(s,mode)
    n=len(old)
    entries=[]
    def put(name,p,model):
        p=torch.cat([p[:n],p[n:][p[n:,10]*255>.5]],0)
        f=d/(name+".sgx")
        f.write_bytes(encode(p.cpu().numpy()))
        g=decode(f.read_bytes())
        assert len(g)==len(p)
        entries.append(dict(scene=s,arm=name,model=model,source=sha(origin),field=sha(f),
                   size=f.stat().st_size,points=len(g),births=len(g)-n,
                   old_edits=int((p[:n]!=old).any(1).sum())))
    base=evidence(old,z,K,T)
    put("analytic",budget(old,base,"cut"),"none")
    for kind,key in (("aligned",""),("pooled","pool"),("average","mean")):
        net,h=fit.restore(kind,11)
        field,*_=predict(b,net,"on")
        field=torch.cat([field[:n],field[n:][field[n:,10]*255>.5]],0).contiguous()
        put(key+"raw",field,h)
        after=evidence(field,z,K,T)
        safe=decide(old,field,base,after,"safe")
        mixed=torch.cat([base,after[n:]],0)
        changed=(safe[:n]!=old).any(1)
        mixed[:n][changed]=after[:n][changed]
        put(key+"select",budget(safe,mixed,"cut"),h)
        if kind=="aligned":
            for v in ("cut","even","rotate","strong","fade"):
                put(v,budget(field,after,v),h)
            for v in ("keep","all","safe"):
                put(v,decide(old,field,base,after,v),h)
            local=budget(safe,mixed,"cut")
            local[:n]=safe[:n]
            put("locked",local,h)
        del net
    items={r["arm"]:r for r in entries}
    assert set(items)==set(ARMS) and items["keep"]["old_edits"]==0
    assert items["raw"]["births"]==items["all"]["births"]>=items["safe"]["births"]
    assert items["cut"]["points"]==items["even"]["points"]==items["rotate"]["points"]
    print(s,mode,items["raw"]["old_edits"],items["safe"]["old_edits"],items["safe"]["births"])
    atomic(d/"sealed.json",[items[a]for a in ARMS])


def score(s,mode):
    dest=home(mode)
    d=dest/"inputs"/s
    d.mkdir(parents=True,exist_ok=True)
    path=reference(s,mode)
    p=d/"seed.sg16"
    if not p.exists():
        p.symlink_to(path)
    assert p.samefile(path)
    atomic(d/"seal.json",dict(files={"seed.sg16":sha(p)}))
    (dest/"results").mkdir(exist_ok=True)
    with patch.multiple(evaluation,MAPS=dest/"maps",ARMS=ARMS,BANK=dest/"inputs",
                        ALL=("compact",*ARMS)),patch.object(controls,"ROOT",dest):
        evaluation.score(s)
    if mode=="direct":
        before={r["arm"]:r for r in read(ROOT/"results"/("panel_"+s+".csv"))}
        now={r["arm"]:r for r in read(dest/"results"/("panel_"+s+".csv"))}
        for k,n in (("raw","aligned_11"),("poolraw","pooled_11"),("meanraw","average_11")):
            print(k,"repeat",float(now[k]["ok10_pct"])-float(before[n]["ok10_pct"]))
            assert abs(float(now[k]["ok10_pct"])-float(before[n]["ok10_pct"]))<.02


def queue():
    jobs={f"make_{m}_{s}":(set(),"v6_surface",["build",s,m],[f"surface/{m}/maps/{s}/sealed.json"])
          for m in FAMILIES for s in DEV}
    upstream=set(jobs)
    jobs.update({f"read_{m}_{s}":(upstream,"v6_surface",["score",s,m],[f"surface/{m}/results/panel_{s}.csv"])
                 for m in FAMILIES for s in DEV})
    run("surface",jobs,6)
    for m in FAMILIES:
        rows=[]; summaries=[]
        for s in DEV:
            f=home(m)/"maps"/s
            items=json.loads((f/"sealed.json").read_text())
            assert all(sha(f/(r["arm"]+".sgx"))==r["field"] for r in items)
            if s not in PRIVATE:
                summaries.extend(items)
            rows+=read(home(m)/"results"/("panel_"+s+".csv"))
        controls.save(m+"_fields",summaries)
        controls.save(m+"_surface",rows)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        with setup():
            {"build":build,"score":score}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
