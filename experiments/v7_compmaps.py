"""Internal-only mapping contrast for the second physical-object architecture."""
import os
import sys
import json
import torch
from experiments import v7_inner as inside
from experiments.v7_competition import KINDS,restore,verify
from experiments.v7_radiometry import block,additional
from experiments.v7_owner import VALID
from experiments.v7_windows import files,WINDOWS
from experiments.v7_map import ROOT,run,sha,read,emit,setup
from experiments.v5_summary import verify_group
from splatgain.v7_photomap import posterior,refine
from splatgain.v7_write import revise

GROUP="comp_inner"
DEST=inside.HERE/GROUP
ACTORS=(*KINDS,"local")
VERSIONS=("main","locked","adaptive","gated","surface")
TWEAKS=("mute","fixed","permute","nocross","uniform","nocolor","nophotofit","nomatch")
BIRTHS=("unfiltered","gated","calibrated","surface","photo","corroborated","tight","rare","negative")
ARMS=("protected","G","analytic",*(k+"_"+v for k in ACTORS for v in VERSIONS),
      *TWEAKS,"sharp","strong","care","untinted","noold","nonew","norigid",
      *("birth_"+k+"_"+str(j)for k in BIRTHS for j in (1,4,12)))


@torch.inference_mode()
def predict(s,net,variant="live"):
    pack,_=files(s,"real",False)
    extra=additional(s,"real")
    rows=[];res=[]
    for i in range(WINDOWS):
        b,truth=block(s,"real",i,False)
        assert truth is None
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=net(b,variant)
        rows.append(inside.result(pred))
        res.append(pred["confidence"].sigmoid().half())
    result=inside.decode_record(pack,rows)
    result["confidence"]=torch.cat(res,1)
    result["stereo"]=extra["stereo"].transpose(0,1).flatten(1,2).contiguous().cuda()
    return result


def update(field_pack,record,*,adjust=True,profile="main",variant="live",color=True):
    raw,base,f,ev,rgb,d,k,T=field_pack
    q=posterior(record)if adjust else record
    current,count=revise(f,ev,q,rgb,d,k,T,profile=profile,variant=variant)
    if color:
        current=inside.colors(current,base,k,T,d,rgb)
    return current,count


@torch.inference_mode()
def build(s):
    if s not in VALID:
        raise ValueError("calibration only")
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    terms=inside.sensor(s)
    raw,base,f,ev,rgb,d,k,T=terms
    collector=inside.Collector(DEST/"maps"/s,s,sha(inside.sealed(s,"field.pt")))
    collector.put("protected",raw)
    original=inside.DEST/"maps"/s
    refs={q["arm"]:q for q in json.loads((original/"sealed.json").read_text())}
    for label,name in (("G","joint_main"),("analytic","analytic_main")):
        p=original/(name+".sgx")
        assert sha(p)==refs[name]["field"]
        collector.put(label,p.read_bytes(),refs[name]["model"])
    for tag in ACTORS:
        net,h=restore(tag,11)
        r=predict(s,net)
        def save(name,record,**kwargs):
            active,totals=update(terms,record,**kwargs)
            collector.put(name,active,h,totals)
            return active
        save(tag+"_main",r,adjust=False)
        save(tag+"_locked",r,adjust=False,variant="locked")
        field=save(tag+"_adaptive",r)
        for method in BIRTHS if tag=="joint" else ("gated","surface"):
            steps=(1,4,12)if tag=="joint"else (4,)
            for j,q,proposed in refine(field,r,ev,rgb,d,k,T,method,steps):
                counts=(proposed,len(q)-len(field),0,0)
                if tag=="joint":
                    collector.put("birth_"+method+"_"+str(j),q,h,counts)
                if j==4 and method in ("gated","surface"):
                    collector.put(tag+"_"+method,q,h,counts)
        if tag=="joint":
            for flag in TWEAKS:
                save(flag,predict(s,net,flag))
            for mode in ("sharp","care","strong"):
                save(mode,r,profile=mode)
            save("untinted",r,color=False)
            for flag in ("noold","nonew","norigid"):
                save(flag,r,variant=flag)
        del net,r
    collector.finish(ARMS)


def measure(s):
    assert s in VALID
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    folder=DEST/"maps"/s
    meta=json.loads((folder/"sealed.json").read_text())
    assert [q["arm"]for q in meta]==list(ARMS)
    rows=inside.assess(s,list(inside.probes(s)),inside.clouds(folder,meta))
    emit.save("comp_inner_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"build":build,"measure":measure}[sys.argv[1]](sys.argv[2])
    else:
        verify_group(ROOT,"own_inner",8)
        for k in ACTORS:
            verify(k,11)
        tasks={s:(set(),"v7_compmaps",["build",s],[f"object_study/comp_inner/maps/{s}/sealed.json"])for s in VALID}
        deps=set(tasks)
        tasks.update({"read_"+s:(deps,"v7_compmaps",["measure",s],[f"results/comp_inner_{s}.csv"])for s in VALID})
        run(GROUP,tasks,3)
        emit.save("comp_inner_maps",[q for s in VALID for q in json.loads((DEST/"maps"/s/"sealed.json").read_text())])
        emit.save("comp_inner_scores",[q for s in VALID for q in read(ROOT/"results"/("comp_inner_"+s+".csv"))])
