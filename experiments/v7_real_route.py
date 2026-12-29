"""Transfer K's calibrated successors to the existing streams without scoring the input cameras as queries."""
import sys
import os
import torch
from experiments.v7_real_grid import ACTORS,ARMS,stage
from experiments.v7_real_packets import load,aligned,PROBES,MODES,ROOT,setup
from experiments import v7_interdependence as paired,v7_observed_fit as plain
from experiments.v7_observed_field import infer,retire,shift,birth,encode,decode
from experiments.v7_map import Seal,queue,score
from experiments.v5_summary import verify_group
from splatgain.v7_revisit import collect,decide,apply
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_lock import opacity


@torch.inference_mode()
def build(s,m,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.095)
    c,z,k,T,initial,upper,anchor,fold,total=aligned(s,m)
    b,r=load(s,m)
    g=torch.tensor(decode(initial),device="cuda")
    assert len(T)==r["selected"]and len(g)==r["slots"]and total==r["writes"]
    d=torch.tensor(z.astype("f")/5000.,device=g.device)
    rgb=torch.tensor(c,device=g.device).contiguous()
    n,h,w=d.shape
    out=Seal(stage(j),s,m)
    def put(name,raw,weight="none",origin=None):
        if origin is None:
            less=more=born=0
        else:
            peaks=opacity(raw)
            delta=peaks.astype(int)-origin
            less=int((delta<0).sum())
            more=int((delta>0).sum())
            born=int((peaks[len(g):]>0).sum())
        out.put(name,raw,model=weight,source=r["sensor"],less=less,more=more,born=born,
                selected=n,total=total)
        print(s,m,name,less,more,born,flush=True)
    put("anchor",anchor)
    put("initial",initial)
    put("upper",upper)
    for key in ACTORS:
        family,kind=key.split("_")
        net,hsh=(plain if family=="L"else paired).restore("joint"if kind=="none"else kind,j)
        decision=infer(net,b,"none"if kind=="none"else "live")
        del net
        positions=shift(T,decision["pose"])
        old=retire(g,b,decision)
        new=birth(b,decision,k,positions,h,w)
        code=encode(torch.cat([old,new]).cpu().numpy())
        target=opacity(code)
        a=target.copy()
        a[:len(g)]=opacity(initial)
        a[len(g):]=0
        raw=replace_opacity(code,a)
        x=torch.tensor(a,device=g.device)
        y=torch.tensor(target,device=g.device)
        stats=collect(raw,x,y,k,T,d,rgb,fold)
        flag=decide(stats,x,y,len(g))["safe"]
        put(key+"_empty",raw,hsh,a)
        put(key+"_full",code,hsh,a)
        put(key+"_safe",apply(raw,x,y,flag),hsh,a)
        del stats,decision,new,old
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    if len(sys.argv)>2:
        label,s,m=sys.argv[2:]
        assert s in PROBES and m in MODES
        if label=="build":
            build(s,m,j)
        else:
            assert label=="score"
            score(stage(j),s,m,ARMS)
    else:
        verify_group(ROOT,"real_apertures",18)
        verify_group(ROOT,f"interdependent_{j}",4)
        verify_group(ROOT,f"observed_fit_{j}",5)
        queue(stage(j),"v7_real_route",ARMS,scenes=PROBES,workers=2,arguments=(str(j),))
