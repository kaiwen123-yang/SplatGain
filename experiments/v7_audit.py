"""Offline recount. --live additionally checks D57 raw files and predecessor receipts."""
import argparse
import os
from pathlib import Path
from experiments.v5_audit import read,sha
from experiments.v5_summary import verify_group

HERE=Path(__file__).resolve().parents[1]
PUBLIC=HERE/"results/v7"
OLD=HERE/"results/v6"


def trace(d,root):
    tables={}
    for k in ("trace","parallax","rays","opacity"):
        table=read(d/(k+".csv"))
        assert table
        tables[k]=table
        if root:
            actual=[t for s in ("vista","vista_new","vista_b3","office") for t in read(d/(k+"_"+s+".csv"))]
            assert actual==table
    if root:
        for k in ("trace","parallax","rays"):
            verify_group(root,k,4)
    def key(q):
        return q["scene"],q.get("view",q.get("index")),q["radius"]
    old={key(q):int(q["together3"]) for q in read(OLD/"visibility.csv")if q["arm"]=="base" and int(q["together3"])}
    assert len(old)==42
    by={key(q):q for q in tables["trace"]}
    assert len(by)==len(tables["trace"])==len(tables["parallax"])==len(old)
    assert len(tables["rays"])==21*len(old) and len(tables["opacity"])==2*len(old)
    for q in tables["parallax"]:
        a=by[key(q)]
        assert old[key(q)]==int(q["support"])==int(a["all3"])==int(q["n"])==int(a["n"])
        assert (a["straddle"],a["same_scale"],a["sensor_shape"])==(q["flanked"],q["local"],q["correct"])
        for k in ("joint","any"):
            u=[int(a[k+"_"+name])for name in ("ridge","center","one","two","unique")]
            assert u==sorted(u,reverse=True)
        assert all(int(a["joint_"+k])<=int(a["any_"+k]) for k in ("ridge","center","one","two","unique"))
        if root:
            import numpy as np
            s,i,r=key(q)
            with np.load(root/"trace"/s/f"{i}_{r}.npz")as t:
                assert len(t["ix"])==old[key(q)] and len(t["ix"])==len(np.unique(t["ix"][:,1]))
                assert all(int(t[k].sum())==int(a[k])for k in t.files if k not in ("ix","ref"))
            with np.load(root/"rays"/s/f"{i}_{r}.npz")as t:
                assert t["ed"].shape==(old[key(q)],3)
                assert np.allclose(t["front"],t["initial"]+t["learned"]+t["inserted"])
    for a in tables["opacity"]:
        assert int(a["count"])==old[key(a)]*(2 if a["role"]=="flank"else 1)
        assert int(a["wrong"])==sum(int(a[k]) for k in ("lacking","occluded","mixed"))
        assert float(a["max_error"])<1.e-4
    curves=read(OLD/"profiles.csv")
    for r,n in (("3",1214),("7",5870)):
        def val(data,col,**where):
            return sum(int(q[col])for q in tables[data]if q["radius"]==r and all(q[k]==v for k,v in where.items()))
        assert val("trace","n")==n
        for a in ("compact","safe","twice"):
            legacy,=[q for q in curves if (q["arm"],q["radius"],q["cm"])==(a,r,"10")]
            for u,v in (("valid","valid"),("depth","band"),("gap","separated"),("shape","correct")):
                assert val("rays",u,arm=a)==int(legacy[v])
        print("offset",r,"n",n,"straddle",val("parallax","opposite"),
              "exact centre stages",*[val("trace","joint_"+k)for k in ("ridge","center","one","two","unique")])
        print("shape",*[val("rays","shape",arm=a)for a in ("compact","safe","twice","max_weight","median","candidate")])
        print("flank errors",*[val("opacity",k,role="flank")for k in ("wrong","lacking","occluded","mixed")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    trace(root/"results" if root else PUBLIC,root)
