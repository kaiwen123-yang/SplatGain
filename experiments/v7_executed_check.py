"""All O runs use the very same initial tensors and examples as the matched N seed."""
from unittest.mock import patch
import math
import argparse
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,verify_group
from experiments import v7_counter_check as control
from experiments.v7_executed_grid import ACTORS,ARMS,stage,SEEDS
from experiments.v7_protocol import PLACE


def check(d,root,j):
    name=f"executed_{j}"
    ref=read(d/f"countervalue_{j}_models.csv")[0]
    before=read(d/f"countervalue_{j}_validation.csv")
    models=read(d/f"{name}_models.csv")
    scores=read(d/f"{name}_validation.csv")
    pilot=read(d/"executed_pilot.csv")
    assert [r["kind"]for r in models]==[r["kind"]for r in pilot]==list(ACTORS)
    assert len({t["weights"]for t in models})==len(ACTORS)and len(scores)==72
    if root:
        from experiments.v7_executed import verify
        verify_group(root,name,len(ACTORS))
    for r in models:
        assert all(r[k]==ref[k]for k in ("parameters","start","schedule","seed","steps"))
        k=r["kind"]
        group=[t for t in scores if t["kind"]==k]
        if root:
            a,b=verify(k,j)
            assert {z:str(v)for z,v in a.items()}==r and group==[{z:str(v)for z,v in t.items()}for t in b]
        for s in PLACE:
            for v in ("real","motion","mixed"):
                x,=[q for q in group if q["variant"]==v and q["scene"]==s]
                y,=[q for q in before if q["variant"]==v and q["scene"]==s and q["kind"]=="joint"]
                assert all(x[key]==y[key]for key in ("before_t","before_r","center_n","side_n","rear_n"))
                assert all(math.isfinite(float(x[a]))for a in ("loss","layer","cause","camera","auxiliary"))
                for prefix,n in (("c",4),("l",3)):
                    for a in range(n):
                        assert sum(int(x[f"{prefix}{a}{i}"])-int(y[f"{prefix}{a}{i}"])for i in range(n))==0
        def sm(field):
            return sum(int(t[field])for t in group if t["variant"]=="mixed")
        def avg(field):
            return mean(float(t[field])for t in group if t["variant"]=="mixed")
        macro=mean(sm(f"c{i}{i}")/sum(sm(f"c{i}{a}")for a in range(4))for i in range(4))
        print(j,k,round(macro,6),round(10*avg("after_t"),5),round(5*avg("after_r"),5),round(avg("auxiliary"),6))
    return {r["kind"]:r["weights"]for r in models}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--live",action="store_true")
    p.add_argument("--maps",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    ids=check(d,root,opt.seed)
    if opt.maps:
        with patch.multiple(control,ARMS=ARMS,ACTORS=ACTORS,stage=stage):
            control.maps(d,root,opt.seed,ids)
