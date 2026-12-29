"""Audit separated pose sensitivity, keeping sampled diagnostic and official figures distinct."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group,COR
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import SCENES

NAMES=("identity","first","second","coupled","reverse","shuffle")
MAPS=("protected","joint_11")


def check(d,root):
    table=read(d/"camera_probe.csv")
    rows={(r["start"],r["scene"],r["arm"],r["pose"]):r for r in table}
    assert len(table)==len(rows)==216
    if root:
        verify_group(root,"camera_probe",18)
        assert table==[t for m in ("direct","prior")for s in PROBES for t in read(d/f"camera_probe_{m}_{s}.csv")]
    for m in ("direct","prior"):
        primary={(r["scene"],r["arm"]):r for r in read(d/f"route_eval_{m}.csv")}
        for s in PROBES:
            ref=rows[m,s,"protected","identity"]
            for tag in NAMES:
                for a in MAPS:
                    t=rows[m,s,a,tag]
                    z=rows[m,s,"protected",tag]
                    assert t["views"]==primary[s,a]["views"] and t["lost"]==primary[s,a]["lost"]
                    assert 0<=int(t["moved"])<=int(t["views"])-int(t["lost"])
                    assert 0.<=float(t["mean_mm"])<=150.0001 and 0.<=float(t["mean_mrad"])<=75.0001
                    assert all(t[k]==z[k]for k in ("moved","mean_mm","mean_mrad")if k in z)
                    assert t["valid"]==ref["valid"]
                    if tag=="identity":
                        assert int(t["moved"])==int(t["heal"])==int(t["harm"])==0
                    assert sum(int(t[k])for k in ("ok10","near","far","miss"))==int(t["valid"])
                    assert int(t["ok10"])-int(rows[m,s,a,"identity"]["ok10"])==int(t["heal"])-int(t["harm"])
                    for i in (0,1):
                        key=f"group{i}_"
                        assert all(t[k]==z[k]for k in t if k.startswith(key))
                        assert int(t[key+"observed"])==sum(int(t[key+k])for k in ("match10","before","behind"))
                        assert int(t[key+"match3"])<=int(t[key+"match10"])
        for title,scenes in (("corridor",COR),("objects",SCENES),("TUM",("1_desk","1_room"))):
            for a in MAPS:
                for tag in NAMES:
                    def total(k,mode=tag):
                        return sum(int(rows[m,s,a,mode][k])for s in scenes)
                    def mean(k):
                        return sum((int(r["views"])-int(r["lost"]))*float(r[k])for r in
                           (rows[m,s,a,tag]for s in scenes))/(total("views")-total("lost"))
                    print(m,title,a,tag,total("valid"),round(mean("mean_mm"),3),round(mean("mean_mrad"),3),
                         round(100.*total("ok10")/total("valid"),5),total("heal"),total("harm"),
                         *[total(f"group{i}_match10")-total(f"group{i}_match10","identity")for i in (0,1)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opts=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    check(root/"results"if root else PUBLIC,root)
