"""Reconcile continuous opacity bounds and constructive shared-peak witnesses against actual SGX counts."""
import os
import argparse
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_compare import SCENES

ITEMS={"v6":("rays","twice"),"protected":("route_eval","protected"),"candidate":("route_eval","enriched"),
       "G":("route_eval","joint_11"),"limited":("renew","posterior_care"),"direction":("slope","forward")}


def check(d,root):
    rows=read(d/"capacity.csv")
    index={(r["scene"],r["view"],r["radius"],r["arm"]):r for r in rows}
    assert len(rows)==len(index)
    if root:
        verify_group(root,"capacity",4)
        original=[r for s in SCENES for r in read(d/("capacity_"+s+".csv"))]
        assert rows==[{k:r.get(k,"")for k in rows[0]}for r in original]
    trace=read(d/"trace.csv")
    for k in ITEMS:
        ref,contrast=ITEMS[k]
        for radius,n in (("3",1214),("7",5870)):
            data=[t for t in rows if t["radius"]==radius and t["arm"]==k]
            def sm(key):
                return sum(int(t[key])for t in data)
            assert sm("n")==n
            for q in trace:
                if q["radius"]==radius and int(q["n"])>0:
                    assert index[q["scene"],q["view"],radius,k]["n"]==q["n"]
            if ref=="rays":
                orig=sum(int(q["shape"])for q in read(d/"rays.csv")if q["arm"]==contrast and q["radius"]==radius)
            else:
                orig=sum(int(q[f"r{radius}_shape"])for q in read(d/("assay_"+ref+".csv"))
                         if q["arm"]==contrast and q["mode"]=="direct")
            assert orig==sm("original")
            for q in data:
                v=lambda h:int(q[h])
                assert float(q["max_error"])<.0001
                assert 0<=v("original")<=v("envelope")<=v("bands")<=v("covered")<=v("n")
                if radius=="3":
                    assert v("witness")<=v("envelope")and max(v("old"),v("rest"),v("joint"))<=v("witness")
                    assert min(v("old"),v("rest"),v("joint"))>=v("original")
                    assert v("old")-v("need_old")==v("rest")-v("need_rest")
                else:
                    assert not q["joint"]and not q["witness"]
            print(k,radius,*[sm(key)for key in ("n","original","covered","center","sides","bands","envelope")],
                *([sm(key) for key in ("old","rest","joint","witness","need_old","need_rest")]if radius=="3"else []))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"]) if opt.live else None
    check(root/"results" if root else PUBLIC,root)
