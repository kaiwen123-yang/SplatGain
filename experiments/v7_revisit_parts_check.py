"""Check exact pixel transitions against each actor's own empty update, not a change of marginal counts."""
import os
from pathlib import Path
import argparse
from experiments.v7_results import PUBLIC,read,verify_group,COR
from experiments.v7_virtual_check import table
from experiments.v7_lineage_check import publish

STAGE="revisit_parts"
ACTORS=("L_joint","L_outer","M_joint","M_pooled")
MODELS=("full","safe")
SCENES=tuple(COR)
KEYS=("valid","ok10","close","miss","ok2","repair","damage","new_close","fix_close","new_miss",
      "fix_miss","damage_close","damage_miss","damage_edge","repair_close","repair_miss")
PARTS=("reduce","raise","birth")


def partition(x):
    # Six times the permutation average, retained as an exact signed integer.
    value=[]
    for bit in (1,2,4):
        total=sum((2 if i in (0,7-bit)else 1)*(x[i|bit]-x[i])for i in range(8)if not i&bit)
        value.append(total)
    assert sum(value)==6*(x[7]-x[0])
    return value


def check(d,root=None):
    records=read(d/(STAGE+".csv"))
    key={(t["mode"],t["scene"],t["actor"],t["update"],int(t["subset"])):t for t in records}
    assert len(key)==len(records)==384
    if root:
        verify_group(root,STAGE,6)
        assert records==[r for m in ("direct","prior")for s in SCENES for r in read(d/f"{STAGE}_{m}_{s}.csv")]
    effects=[]
    for m in ("direct","prior"):
        reference=table(read(d/f"neighbors_route_11_{m}.csv"))
        for name in ACTORS:
            for policy in MODELS:
                summary={k:[0]*8 for k in KEYS}
                for s in SCENES:
                    rows=[key[m,s,name,policy,i]for i in range(8)]
                    for i,q in enumerate(rows):
                        a={k:int(q[k])for k in (*KEYS,"changed","views")}
                        if i in (0,7):
                            prior=reference[s,name+"_"+("empty"if i==0 else policy)]
                            assert all(a[k]==int(prior[k])for k in ("valid","ok10","ok2","close","miss","views"))
                        assert a["ok10"]-int(rows[0]["ok10"])==a["repair"]-a["damage"]
                        assert a["miss"]-int(rows[0]["miss"])==a["new_miss"]-a["fix_miss"]
                        assert a["close"]-int(rows[0]["close"])==a["new_close"]-a["fix_close"]
                        assert a["damage_close"]+a["damage_miss"]<=a["damage"]
                        assert a["repair_close"]+a["repair_miss"]<=a["repair"]
                        assert a["damage_edge"]<=a["damage"]
                        assert a["changed"]==sum(int(rows[j]["changed"])for j in (1,2,4)if j&i)
                        for k in KEYS:
                            summary[k][i]+=a[k]
                parts={k:partition(v)for k,v in summary.items()}
                for p,part in enumerate(PARTS):
                    effects.append(dict(mode=m,actor=name,update=policy,part=part,divisor=6,
                                      **{k:v[p]for k,v in parts.items()}))
                print(m,name,policy,*[summary[k][7]-summary[k][0]for k in ("ok10","repair","damage","close","miss")],
                    *[tuple(round(q/6,1)for q in parts[k])for k in ("ok10","damage","miss","new_close")])
    return effects


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    result=check(d,root)
    publish(d/"revisit_parts_effects.csv",result,opt.write)
