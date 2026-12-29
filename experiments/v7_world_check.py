"""Audit both mappings in the original writing cameras and check GO submap placement."""
import os
from pathlib import Path
import argparse
from experiments.v7_results import COR,PUBLIC,read,verify_group


def check(d,root):
    data=read(d/"source_replay.csv")
    index={(q["scene"],q["resolution"]):q for q in read(d/"returned_pose.csv")}
    assert len(index)==6 and len(data)==18
    if root:
        verify_group(root,"source_replay",6)
        assert data==[row for level in ("low","native")for s in COR for row in read(d/f"source_replay_{level}_{s}.csv")]
    for (s,level),info in index.items():
        group=[q for q in data if q["resolution"]==level and q["scene"]==s]
        assert [(q["field"],float(q["variance"]))for q in group]==[
            (kind,sigma)for kind in ("own","go")for sigma in ((.09,.09/16.)if level=="low"else (.09,))]
        assert len({v["valid"]for v in group})==1
        for row in group:
            assert info["valid"]=="1"and row["points"]==info[row["field"]+"_points"]
            assert row["writes"]==info["writes"]and int(row["width"])==(160 if level=="low"else 640)
            assert 0<int(row["submaps"]) and row["world_points"]==info["go_points"]
            assert int(row["over_10um"])==0 and float(row["world_max"])<=1.e-5
            assert 0.<=float(row["quaternion_angle"])<1.e-6 and float(row["scale_delta"])==float(row["logit_delta"])==0.
            assert int(row["replay_depth"])==int(row["replay_alpha"])==0
            assert 0<=int(row["ok2"])<=int(row["ok10"])
            assert sum(int(row[k])for k in ("ok10","near","miss"))<=int(row["valid"])
            assert all(0<=int(row[k])<=int(row["valid"])for k in ("peak","median","light_support","broad"))
    for name in ("own","go"):
        for width,sigma in ((160,.09),(160,.09/16.),(640,.09)):
            series=[q for q in data if q["field"]==name and int(q["width"])==width and float(q["variance"])==sigma]
            assert len(series)==3 and sum(int(q["writes"])for q in series)==578
            total=sum(int(q["valid"])for q in series)
            print(name,width,sigma,total,*[round(100*sum(int(q[k])for q in series)/total,5)
                                        for k in ("ok10","miss","near","median","peak")])
    print("world",max(float(q["world_max"])for q in data),max(float(q["quaternion_angle"])for q in data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    args=p.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    check(root/"results"if root else PUBLIC,root)
