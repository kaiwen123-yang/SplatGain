"""Write-only shared optical changes. No access to the held objects or to reference scores."""
import json
import os
import sys
import cv2
import torch
from experiments.v7_map import setup,source,Seal,queue,score,run,ROOT,read,emit,sha
from experiments.v7_virtual_spec import STAGE,INNER,ARMS,DESIGNS
from experiments.v7_trace import SCENES
from experiments.v7_owner import VALID
from experiments.v7_scanbank import source as sensor,sealed
from experiments.v7_inner import Collector
from splatgain.v5_wire import decode
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_replenish import camera
from splatgain.v7_virtual import intermediate,project
from splatgain.v7_virtual_fit import fit,rows,concatenate


def inputs(s):
    if s in SCENES:
        c,z,k,T,g=source(s,"direct")
        folder=ROOT/"route_eval/direct/maps"/s
        entries={r["arm"]:r["field"]for r in json.loads((folder/"sealed.json").read_text())}
        def at(tag):
            file=folder/(tag+".sgx")
            assert sha(file)==entries[tag]
            return file.read_bytes()
        base=at("protected")
        field=at("enriched")
    else:
        assert s in VALID
        c,z,k,T,g=sensor(s)
        base=sealed(s,"protected.sgx").read_bytes()
        field=sealed(s,"candidate.sgx").read_bytes()
    return c,z,k,T,g,base,field


def virtual(when,d,rgb,k,T):
    b,h,w=d.shape
    if when=="raw":
        p=d.new_zeros(b,h,w,16)
        p[...,2]=d
        p[...,3]=((d>=.3)&(d<=8.)).float()*2.
        return T,p
    poses=d.new_tensor(T)
    leave=when=="omit"
    Q=T if leave else intermediate(T,{"half":.5,"quarter":.25,"three":.75}[when])
    q=d.new_tensor(Q)
    left=torch.arange(len(q),device=d.device)
    p=d.new_empty(len(q),h,w,16)
    for i in range(0,len(q),4):
        sec=slice(i,i+4)
        p[sec]=project(d,rgb,k,poses,q[sec],left[sec],omit=leave)
    return Q,p


def tapes(g,d,rgb,k,T):
    K,V=camera(k,T,g)
    h,w=d.shape[1:]
    asks={("half","double",3)}
    for plan in DESIGNS.values():
        if plan.at not in ("multi","dual"):
            asks.add((plan.at,plan.law,plan.radius))
    table={}
    for when in sorted(set(a[0] for a in asks)):
        Q,p=virtual(when,d,rgb,k,T)
        _,inv=camera(k,Q,g)
        for key in sorted(a for a in asks if a[0]==when):
            table[key]=rows(g,K,inv,h,w,synthetic=p,law=key[1],radius=key[2])
        del p
    for key,items in (("multi",[("quarter","double",3),("half","double",3),("three","double",3)]),
                      ("dual",[("half","double",3),("half","double",7)])):
        evidence,stats=zip(*(table[t]for t in items))
        table[key,"double",3]=concatenate([v for v in evidence if v is not None]),{
            a:sum(q[a]for q in stats)for a in stats[0]}
    protect,stats=rows(g,K,V,h,w,source=d,maximum=512)
    return table,protect,stats


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.082)
    c,z,k,T,original,base,payload=inputs(s)
    rgb=torch.tensor(c,device="cuda").contiguous()
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    g=torch.tensor(decode(payload),device="cuda")
    start=len(original)
    assert start<=len(decode(base))<=len(g)
    initial=(g[:,10]*255.).round().byte()
    assert replace_opacity(payload,initial.cpu().numpy())==payload
    if s in SCENES:
        collector=Seal(STAGE,s,"direct")
    else:
        collector=Collector(ROOT/INNER/"maps"/s,s,sha(sealed(s,"candidate.sgx")))
    collector.put("protected",base)
    collector.put("candidate",payload)
    table,protect,control=tapes(g,d,rgb,k,T)
    edits=[]
    for name,option in DESIGNS.items():
        rays,n=table[option[:3]]
        allow=None
        if option.segment!="all":
            ids=torch.arange(len(g),device=g.device)
            allow=ids<start if option.segment=="old"else ids>=start
        for j,x,loss in fit(g,rays,protect=protect,strength=option.keep,allow=allow):
            val=(x[:,10]*255.).round().byte()
            assert (val<=initial).all()
            changed=val!=initial
            label=name+"_"+str(j)
            collector.put(label,replace_opacity(payload,val.cpu().numpy()))
            edits.append(dict(scene=s,arm=label,old=int(changed[:start].sum()),added=int(changed[start:].sum()),
               anchors=control["usable"],points=len(x),**n))
            print(s,label,edits[-1],loss,flush=True)
    collector.finish(ARMS)
    emit.save("virtual_edits_"+s,edits)


def internal(s):
    from experiments.v7_inner import assess,clouds,probes
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.088)
    folder=ROOT/INNER/"maps"/s
    records=json.loads((folder/"sealed.json").read_text())
    assert [r["arm"]for r in records]==list(ARMS)
    emit.save("virtual_inner_"+s,assess(s,list(probes(s)),clouds(folder,records)))


def control():
    tasks={s:(set(),"v7_virtual_map",["build",s,"direct"],
              [f"{INNER}/maps/{s}/sealed.json",f"results/virtual_edits_{s}.csv"])for s in VALID}
    done=set(tasks)
    for s in VALID:
        tasks["check_"+s]=(done,"v7_virtual_map",["internal",s],[f"results/virtual_inner_{s}.csv"])
    run(INNER,tasks,2)
    emit.save(INNER+"_maps",[r for s in VALID for r in json.loads((ROOT/INNER/"maps"/s/"sealed.json").read_text())])
    emit.save(INNER+"_scores",[r for s in VALID for r in read(ROOT/f"results/virtual_inner_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if len(sys.argv)==1:
        queue(STAGE,"v7_virtual_map",ARMS,scenes=SCENES,modes=("direct",),workers=2)
    elif sys.argv[1]=="valid":
        control()
    elif sys.argv[1]=="combine":
        from experiments.v5_summary import verify_group
        for group in (STAGE,INNER):
            verify_group(ROOT,group,8)
        emit.save("virtual_edits",[r for s in (*SCENES,*VALID)for r in read(ROOT/f"results/virtual_edits_{s}.csv")])
    elif sys.argv[1]=="build":
        assert sys.argv[3]=="direct"
        build(sys.argv[2])
    elif sys.argv[1]=="internal":
        internal(sys.argv[2])
    else:
        assert sys.argv[1]=="score"and sys.argv[2]in SCENES and sys.argv[3]=="direct"
        score(STAGE,sys.argv[2],"direct",ARMS)
