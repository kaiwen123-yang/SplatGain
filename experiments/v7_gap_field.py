"""How many recovered sections survive new background/foreground coverage?"""
import hashlib
import numpy as np
import torch
from experiments.v7_map import emit,Seal,setup
from experiments.v7_field_runner import launch,location
from experiments.v7_gap_grid import STAGE,BASES,OPTIONS,ARMS
from experiments.v7_moment_field import sealed,sensors,SCENES,load,evidence,Collector,decode,encode
from splatgain.v7_gap_cap import cap
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_countercommit import rearrange
from splatgain.v7_lock import opacity
from splatgain.v7_rgb import correct


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.10)
    d,rgb,k,T,seed,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(location(STAGE,s),s,hashlib.sha256(candidate).hexdigest())
    out.put("protected",base)
    out.put("candidate",candidate)
    rows=[]
    for key in BASES:
        a,b=[sealed(s,"deposit_field",key+"__"+q)for q in ("empty","joint")]
        n=len(opacity(sealed(s,"deposit_field",key)))
        x,y=opacity(a),opacity(b)
        assert (x[n:]==0).all()and np.array_equal(x[:n],y[:n])and replace_opacity(a,y)==b
        g=d.new_tensor(decode(b))
        limits,counts=cap(g,n,k,T,ev)
        variants=dict(empty=a,joint=b)
        for method,v in limits.items():
            variants[method]=replace_opacity(b,v)
        for name in ("tight","wide"):
            variants[name+"_roll"]=rearrange(a,variants[name],n)
        # Separate appearance-only change. Preserve the byte-level geometry including the packed quaternion.
        body=d.new_tensor(decode(variants["wide"]))
        for _ in range(2):
            body[:,11:]=(body[:,11:]+.8*correct(body,seed,k,T,(d,rgb),step=1)).clamp(0,1)
        from splatgain.v5_wire import TYPE
        tint=encode(body.cpu().numpy())
        colors=np.frombuffer(tint,TYPE,count=len(g),offset=40)["rgba"][:,1:]
        tmp=bytearray(variants["wide"][:-32])
        np.frombuffer(tmp,TYPE,count=len(g),offset=40)["rgba"][:,1:]=colors
        variants["wide_tint"]=bytes(tmp)+hashlib.sha256(tmp).digest()
        assert tuple(variants)==OPTIONS
        for method,raw in variants.items():
            label=key+"__"+method
            out.put(label,raw)
            z=opacity(raw)
            assert (z[:n]==x[:n]).all()
            if not method.endswith("_roll"):
                assert (z<=y).all()
            rows.append(dict(scene=s,arm=label,old=n,new=len(z)-n,active=int((z[n:]>0).sum()),
                    amount=int(z[n:].sum()),restricted=counts.get(method,0),sha=hashlib.sha256(raw).hexdigest()))
        print(s,key,counts,torch.cuda.max_memory_allocated(),flush=True)
    out.finish(ARMS)
    emit.save(STAGE+"_edits_"+s,rows)


if __name__=="__main__":
    launch("v7_gap_field",STAGE,ARMS,build,"deposit_field")
