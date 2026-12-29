"""Verify counts for shared-variable post-seal feasibility; includes unused camera directions."""
from pathlib import Path
import os
import argparse
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_capacity_check import ITEMS,SCENES

TESTS=("initial","shared","old","appended","even","odd","permuted")


def check(d,root):
    rows=read(d/"joint_bounds.csv")
    if root:
        verify_group(root,"joint_bounds",4)
        assert rows==[q for s in SCENES for q in read(d/("joint_bounds_"+s+".csv"))]
    limits=read(d/"capacity.csv")
    index={(q["scene"],q["arm"],q["case"],q["view"]):q for q in rows}
    assert len(index)==len(rows)==6*7*30
    for t in rows:
        k=t["scene"],t["arm"],"initial",t["view"]
        initial=index[k]
        assert t["valid"]==initial["valid"]and t["n3"]==initial["n3"]and t["n7"]==initial["n7"]
        assert int(t["ok10"])-int(initial["ok10"])==int(t["gained"])-int(t["harmed"])
        assert int(t["hit3"])<=int(t["center3"])<=int(t["n3"])
        assert int(t["hit7"])<=int(t["center7"])<=int(t["n7"])
        if t["n3"]!="0":
            row,=[q for q in limits if q["scene"]==t["scene"]and q["arm"]==t["arm"]
                  and q["view"]==t["view"]and q["radius"]=="3"]
            assert row["original"]==initial["hit3"]and int(t["hit3"])<=int(row["envelope"])
    for a in ITEMS:
        for tag in TESTS:
            group=[r for r in rows if r["arm"]==a and r["case"]==tag]
            def sm(k):
                return sum(int(t[k])for t in group)
            assert sm("n3")==1214 and sm("n7")==5870
            if tag in ("even","odd"):
                continue
            for s in SCENES:
                sample=[t for t in group if t["scene"]==s]
                assert len({t["edits"]for t in sample})==len({t["replay"]for t in sample})==1
            print(a,tag,*[sm(k)for k in ("hit3","center3","hit7","gained","harmed","miss")])
        opposite=[t for t in rows if t["arm"]==a and t["case"]in ("even","odd")and t["role"]=="other"and int(t["n3"])]
        assert sum(int(t["n3"])for t in opposite)==1214
        assert len({(q["scene"],q["view"])for q in opposite})==len(opposite)
        print(a,"other",sum(int(t["hit3"])for t in opposite),sum(int(t["center3"])for t in opposite))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results" if root else PUBLIC,root)
