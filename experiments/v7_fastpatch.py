"""Same-scene readout of fused optical packets. Reuse frozen maps only as controls."""
import json
import os
import sys
import time
import torch
from experiments.v7_map import ROOT,run,setup,source,score,Seal,queue,sha,read,emit
from experiments.v7_peel import initial,PROBES
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_reveal import geometry
from splatgain.v7_replenish import camera,candidates
from splatgain.v7_fused import observe
from splatgain.v7_project import apply,accumulate
from splatgain.v7_interval import select

STAGE="fastpatch"
CONFIG=("base","filled","main","force","size","stiff","dense")
NEW=("trim","lean","nobirth","aggressive","narrow","targeted","backonly","small")
ARMS=("input",*("ref_"+v for v in CONFIG),*("new_"+v for v in CONFIG),*NEW)


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.22)
    c,z,k,T,_=source(s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    raw,h=initial(s,m)
    g=torch.tensor(decode(raw),device="cuda")
    K,V=camera(k,T,g)
    ref=ROOT/"project"/m/"maps"/s
    meta={t["arm"]:t for t in json.loads((ref/"sealed.json").read_text())}
    collector=Seal(STAGE,s,m)
    def put(tag,f):
        collector.put(tag,f,source=h)
    put("input",raw)
    for arm in CONFIG:
        path=ref/(arm+".sgx")
        assert sha(path)==meta[arm]["field"]
        put("ref_"+arm,path.read_bytes())
    times=[]
    base=None
    for j in range(3):
        for compact in ((0,1)if j%2==0 else (1,0)):
            torch.cuda.reset_peak_memory_stats()
            start=sync()
            pair=observe(rgb,d,k,T,g,compact=bool(compact))
            measured=sync()-start
            peak=torch.cuda.max_memory_allocated()
            if base is None:
                base=tuple(q.half().cpu()for q in pair)
            changed=[int((q.half().cpu()!=u).sum())for q,u in zip(pair,base)]
            times.append(dict(scene=s,rep=j,compact=compact,seconds=measured,peak=peak,
                         count_changed=changed[0],witness_changed=changed[1]))
            print(s,j,compact,round(measured,4),peak,changed)
            del pair
    emit.save("half_"+s,times)
    obs,aux=(t.cuda().float()for t in base)
    del base
    add=geometry(rgb.float()/255.,d,k,T,obs)
    field=torch.cat([g,add])
    put("new_base",field)
    rear,pad=candidates(field,k,T,d,rgb,obs,aux)
    full=torch.cat([field,rear,pad])
    put("new_filled",full)
    stats,_=accumulate(full,K,V,d,obs,aux)
    put("new_main",apply(full,stats))
    put("new_force",apply(full,stats,gain=2.))
    put("new_size",apply(full,stats,amplitude=0.))
    put("new_stiff",apply(full,stats,scale=24.,gain=3.7,penalty=.04,keep=.35))
    dense,_=accumulate(full,K,V,d,obs,aux,mode="interval")
    put("new_dense",apply(full,dense))
    own,_=accumulate(g,K,V,d,obs,aux)
    put("nobirth",apply(g,own,gain=2.))
    replacement=torch.cat([g,rear,pad])
    back,_=accumulate(replacement,K,V,d,obs,aux)
    put("backonly",apply(replacement,back,gain=2.))
    for name,limit in (("trim",750),("lean",1750)):
        small=torch.cat([g,geometry(rgb.float()/255.,d,k,T,obs,cap=limit)])
        cost,_=accumulate(small,K,V,d,obs,aux)
        put(name,apply(small,cost,gain=2.))
        if name=="trim":
            put("small",small)
        else:
            put("aggressive",apply(small,cost,gain=3.7,penalty=.04,keep=.35))
    # Limit high-frequency births to locations adjacent to confirmed slits.
    _,clear,_,_=select(obs,aux,"cross")
    vicinity=torch.nn.functional.max_pool2d(clear.float(),9,1,4)
    obs[...,9]*=vicinity
    narrow=torch.cat([g,geometry(rgb.float()/255.,d,k,T,obs,cap=3500)])
    put("narrow",narrow)
    cost,_=accumulate(narrow,K,V,d,obs,aux)
    put("targeted",apply(narrow,cost,gain=2.))
    collector.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"project",12)
        queue(STAGE,"v7_fastpatch",ARMS,scenes=PROBES,modes=("direct",),workers=2)
        emit.save("half",[r for s in PROBES for r in read(ROOT/"results"/("half_"+s+".csv"))])
