"""Reconcile the new diagnostics with all v6 fixed centres, including missing measurements."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_compare import SCENES


def verify(d,root=None):
    def by(name):
        t=read(d/(name+".csv"))
        idx={(q["scene"],q["view"],q["radius"]):q for q in t}
        assert len(t)==len(idx)==42
        if root:
            verify_group(root,name,4)
            assert t==[q for s in SCENES for q in read(d/(name+"_"+s+".csv"))]
        return idx
    source,view,cues=map(by,("parallax","clearance","contrast"))
    assert set(view)==set(source)==set(cues)
    for key,q in source.items():
        n=int(q["n"])
        a=view[key]
        c=cues[key]
        assert a["n"]==c["n"]==q["n"] and c["sensor"]==q["available"]
        assert q["correct"]==c["raw"]and q["miss"]==c["no_return"]
        assert 0<=int(c["contrast_missing"])<=min(int(c["weak"]),int(c["no_return"]))
        assert int(c["strong"])<=int(c["weak"])<=int(c["weak_max"])<=int(c["weak_oracle"])<=n
        assert int(c["strong_aligned"])<=int(c["weak_aligned"])<=int(c["weak_max"])
        assert max(int(c["raw"]),int(c["aligned"]))<=int(c["best_shift"])<=int(c["best_point"])<=int(c["sensor"])
        assert int(c["control_strong"])<=int(c["control_weak"])<=int(c["control_n"])
        for prefix in ("all_","same_"):
            v={k[len(prefix):]:int(x)for k,x in a.items()if k.startswith(prefix)}
            assert all(0<=x<=n for x in v.values())
            assert v["valid_projection"]==n and v["both_measured"]+v["insufficient"]==n
            assert v["both_measured"]==v["no_pass"]+v["one"]+v["both_free"]
            assert v["common"]+v["separate"]==v["conflict"]+v["clean"]==v["both_free"]
            assert v["double_common"]<=v["double_each"]<=v["both_free"]
            assert v["free_left"]+v["free_right"]==v["one_or_both"]+v["both_free"]
        if root:
            import numpy as np
            s,i,r=key
            with np.load(root/"clearance"/s/f"{i}_{r}.npz")as flags,np.load(root/"trace"/s/f"{i}_{r}.npz")as old:
                assert np.array_equal(flags["ix"],old["ix"])
                for k in flags.files:
                    if k!="ix":
                        assert flags[k].dtype==np.bool_ and flags[k].shape==(n,)and int(flags[k].sum())==int(a[k])
    for r,n in (("3",1214),("7",5870)):
        for s in ("total",*SCENES):
            series=[k for k in view if k[2]==r and (s=="total" or s==k[0])]
            count=sum(int(view[k]["n"])for k in series)
            if s=="total":
                assert n==count
            print(s,r,count,*[sum(int(view[k]["all_"+q])for k in series)
                 for q in ("insufficient","no_pass","one","both_free","common","double_each","clean","both_occupied")],
                 *[sum(int(cues[k][q])for k in series) for q in ("weak","strong","control_n","control_weak","raw","best_shift","best_point")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    verify(root/"results" if root else PUBLIC,root)
