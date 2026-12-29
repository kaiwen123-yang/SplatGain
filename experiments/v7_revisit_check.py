"""Report per-fold matched changes relative to the published protected policy. Do not merge starts."""
import argparse
from pathlib import Path
import os
import json
from experiments.v7_results import PUBLIC,read,subset,COR
from experiments.v7_compare import SCENES,assay
from experiments.v7_partition_check import PROBES
from experiments.v7_virtual_check import table

STAGE="revisit_check"
ARMS=("initial","upper","anchor","down","up","both","pooled","agreement","supported","robust","safe","only_fix",
      "focus","old","clean","weak","front","light","swapped","barrier")
KEYS=("net","harmed","miss","close","new_front","ok2")


def check(d,root):
    subset(d,root,STAGE,PROBES,("direct","prior"),len(ARMS))
    assay(d,STAGE,root)
    narrow=read(d/f"assay_{STAGE}.csv")
    for m in ("direct","prior"):
        records=table(read(d/f"{STAGE}_{m}.csv"))
        prev=table(read(d/f"compensation_{m}.csv"))
        protected=table(read(d/f"products_{m}.csv"))
        fields=read(d/f"{STAGE}_{m}_maps.csv")
        for s in PROBES:
            source=[v for v in fields if v["scene"]==s]
            if root:
                from experiments.v7_revisit import inputs
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                import numpy as np
                folder=root/STAGE/m/"maps"/s
                source=json.loads((folder/"sealed.json").read_text())
                a,upper,anchor,old,end=inputs(s,m,int(source[0]["old"]))
                for tag,code in (("initial",a),("upper",upper),("anchor",anchor)):
                    assert (folder/(tag+".sgx")).read_bytes()==code
                for t in source:
                    name=t["arm"]
                    if name=="anchor":
                        continue
                    raw=(folder/(name+".sgx")).read_bytes()
                    x=opacity(raw)
                    assert replace_opacity(a,x)==raw
                    if name!="upper":
                        assert (x>=np.minimum(old,end)).all()and (x<=np.maximum(old,end)).all()
                    diff=x.astype(int)-old
                    assert int(t["volume"])==int(np.abs(diff).sum())
                    if name=="safe":
                        counts=np.bincount(diff+255,minlength=511)
                    if name=="swapped":
                        np.testing.assert_array_equal(counts,np.bincount(diff+255,minlength=511))
            if source:
                assert [r["arm"]for r in source]==list(ARMS)
                group={r["arm"]:r for r in source}
                assert all(group["safe"][k]==group["swapped"][k]for k in ("less","more","net","volume"))
                assert int(group["up"]["less"])==int(group["down"]["more"])==0
            for key,baseline in (("anchor",protected[s,"protected"]),("initial",prev[s,"gate_reference_reference"]),
                                 ("upper",prev[s,"gate_stable_raise_only"])):
                assert all(records[s,key][k]==baseline[k]for k in (*KEYS,"sse","obj3_hit","obj7_hit"))
        for name in ARMS:
            def delta(k,s):
                return int(records[s,name][k])-int(records[s,"anchor"][k])
            changes=[sum(delta(k,s)for s in COR)for k in KEYS]
            per_fold=[max(delta(k,s)for s in COR)for k in ("harmed","miss","new_front")]
            probes=[q for q in narrow if q["mode"]==m and q["arm"]==name]
            assert len(probes)==4
            print(m,name,*changes,*per_fold,*[sum(int(q[k])for q in probes)for k in ("r3_shape","r7_shape")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    base=Path(os.environ["SG_RUN"])if opt.live else None
    check(base/"results"if base else PUBLIC,base)
