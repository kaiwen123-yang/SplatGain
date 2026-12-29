"""Count actual revisit repairs relative to each actor's own re-encoded but inactive field."""
import argparse
from pathlib import Path
import os
import json
from experiments.v7_partition_check import PROBES
from experiments.v7_results import PUBLIC,read,subset,COR,sha,verify_group
from experiments.v7_compare import assay
from experiments.v7_virtual_check import table
from experiments.v7_real_grid import ACTORS,ARMS,stage,SEEDS


def inputs(d,root):
    public=read(d/"real_apertures.csv")
    assert len(public)==12 and all(t["scene"]not in COR for t in public)
    if root:
        verify_group(root,"real_apertures",18)
        files=root/"real_apertures"
        rows=[json.loads((files/m/s/"seal.json").read_text())for m in ("direct","prior")for s in PROBES]
        assert public==[{k:str(v)for k,v in t.items()}for t in rows if t["scene"]not in COR]
    else:
        rows=public
    for t in rows:
        assert int(t["first"])==int(t["second"])==9 and int(t["selected"])==18<=int(t["writes"])
        assert int(t["samples"])==18*96*64 and 0<int(t["trusted"])<=int(t["samples"])
        if root:
            assert sha(files/t["mode"]/t["scene"]/"sensor.pt")==t["sensor"]
    print("verified packet descriptions",len(rows))


def check(d,root,j):
    tag=stage(j)
    subset(d,root,tag,PROBES,("direct","prior"),len(ARMS))
    assay(d,tag,root)
    weights={}
    for name,k in (("observed_fit","L"),("interdependent","M")):
        for q in read(d/f"{name}_{j}_models.csv"):
            weights[k+"_"+q["kind"]]=q["weights"]
    weights["M_none"]=weights["M_joint"]
    narrow=read(d/f"assay_{tag}.csv")
    for m in ("direct","prior"):
        records=table(read(d/f"{tag}_{m}.csv"))
        base=table(read(d/f"compensation_{m}.csv"))
        protected=table(read(d/f"products_{m}.csv"))
        fields=read(d/f"{tag}_{m}_maps.csv")
        for s in PROBES:
            for name,ref in (("anchor",protected[s,"protected"]),("initial",base[s,"gate_reference_reference"]),
                             ("upper",base[s,"gate_stable_raise_only"])):
                assert all(records[s,name][k]==ref[k]for k in ("ok10","miss","ok2","sse","obj3_hit","harmed","new_front"))
            available=[r for r in fields if r["scene"]==s]
            if root:
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                import numpy as np
                p=root/tag/m/"maps"/s
                available=json.loads((p/"sealed.json").read_text())
            if not available:
                continue
            assert [q["arm"]for q in available]==list(ARMS)
            rows={t["arm"]:t for t in available}
            for k in ACTORS:
                for act in ("empty","safe","full"):
                    r=rows[k+"_"+act]
                    assert r["model"]==weights[k]and r["source"]==rows["initial"]["source"]
                    assert int(r["selected"])==18<=int(r["total"])
                x,b,c=[rows[k+"_"+op]for op in ("empty","full","safe")]
                assert x["points"]==b["points"]==c["points"]
                for name in ("less","more","born"):
                    assert int(x[name])==0<=int(c[name])<=int(b[name])
                if root:
                    x,b,c=[(p/(k+"_"+op+".sgx")).read_bytes()for op in ("empty","full","safe")]
                    u,v,z=opacity(x),opacity(b),opacity(c)
                    assert np.logical_or(z==u,z==v).all()
                    assert replace_opacity(x,v)==b and replace_opacity(x,z)==c
        for arm in ARMS:
            key=arm.rsplit("_",1)[0]+"_empty"if arm not in ARMS[:3]else "anchor"
            def diff(k,base):
                return sum(int(records[s,arm][k])-int(records[s,base][k])for s in COR)
            count=[q for q in narrow if q["arm"]==arm and q["mode"]==m]
            assert len(count)==4
            print(m,arm,*[diff(k,"anchor")for k in ("ok10","harmed","miss","close","new_front")],
                     *[diff(k,key)for k in ("ok10","miss","close")],*[sum(int(q[k])for q in count)for k in ("r3_shape","r7_shape")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=SEEDS)
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    base=Path(os.environ["SG_RUN"])if opt.live else None
    d=base/"results"if base else PUBLIC
    inputs(d,base)
    if opt.seed:
        check(d,base,opt.seed)
