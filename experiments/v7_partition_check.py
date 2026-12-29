"""Account for lost coverage, new foreground and thin structure across three update families."""
import argparse
import json
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,subset,COR
from experiments.v7_compare import SCENES,assay

PROBES=(*SCENES,"1_desk","1_room",*COR)
ARMS=tuple("set"+str(j)for j in range(8))+("only_rear","only_holes","only_birth","old_rear",
            "old_holes","old_birth","all_no_rear","all_no_holes","all_no_birth")


def allocation(values):
    # Permutation weights 1/3, 1/6, 1/6, 1/3. Compute exact integer numerators.
    out=tuple(sum((2 if s in (0,7-i)else 1)*(values[s+i]-values[s])
             for s in range(8) if not s&i)for i in (1,2,4))
    assert sum(out)==6*(values[7]-values[0])
    return out


def check(d,root):
    subset(d,root,"partition",PROBES,("direct","prior"),len(ARMS))
    assay(d,"partition",root)
    for m in ("direct","prior"):
        scores=read(d/f"partition_{m}.csv")
        index={(q["scene"],q["arm"]):q for q in scores}
        prev={(q["scene"],q["arm"]):q for q in read(d/f"route_eval_{m}.csv")}
        fields=read(d/f"partition_{m}_maps.csv")
        for s in PROBES:
            for i,k in ((0,"origin"),(7,"proposed")):
                assert all(index[s,f"set{i}"][key]==prev[s,k][key]for key in
                           ("ok2","ok10","sse","harmed","miss","obj3_hit","obj7_hit","close"))
            data=[r for r in fields if r["scene"]==s]
            if root:
                import numpy as np
                from experiments.v7_partition import groups,load,replace_opacity
                p=root/"partition"/m/"maps"/s
                data=json.loads((p/"sealed.json").read_text())
                raw,x,y,ids,h0,h1=load(s,m)
                for row,(name,selected) in zip(data,groups(),strict=True):
                    assert (row["arm"],row["origin"],row["target"])==(name,h0,h1)
                    alpha=np.where(np.array(selected,dtype=bool)[ids],y,x)
                    assert (p/(name+".sgx")).read_bytes()==replace_opacity(raw,alpha)
                    assert row["events"]==int(np.count_nonzero(alpha!=x))
            if data:
                assert tuple(x["arm"]for x in data)==ARMS and data[0]["field"]==data[0]["origin"]
                assert data[7]["field"]==data[0]["target"]
                assert len({x["points"]for x in data})==1 and int(data[0]["events"])==0
                for j in range(8):
                    for h,bit in enumerate((1,2,4,4,4)):
                        assert data[j][f"active{h}"]==data[7 if j&bit else 0][f"active{h}"]
        for category,keys,group in (("corridor",("ok10","harmed","miss","close"),COR),
                                    ("objects",("obj3_hit","obj7_hit","ok10","miss"),SCENES)):
            for key in keys:
                values=[sum(int(index[s,f"set{j}"][key])for s in group)for j in range(8)]
                print(m,category,key,values[0],values[7],values[7]-values[0],
                     *[round(v/6,2)for v in allocation(values)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
