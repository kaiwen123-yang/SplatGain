"""Validate fixed indices and report pose versus layer support; never select a mapper from this table."""
import os
import argparse
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_compare import SCENES


def check(d,root):
    if root:
        verify_group(root,"virtual_trace",4)
    ref=read(d/"trace.csv")
    def rows(key):
        t=read(d/(key+".csv"))
        if root:
            assert t==[q for s in SCENES for q in read(d/f"{key}_{s}.csv")]
        return t
    items=rows("virtual_trace")
    coords=rows("virtual_parallax")
    def key(t):
        return (t["scene"],int(t["view"]),int(t["radius"]),int(t["n"]))
    assert sorted(map(key,items))==sorted(map(key,ref))
    assert len(coords)==len(items)*4
    for t in items:
        n=int(t["n"])
        assert 0<=int(t["ranked"])<=int(t["axial"])<=n-int(t["diagonal"])
        for tag in ("nearest","pair","dense","alternate","best"):
            def val(k):
                return int(t[tag+"_"+k])
            assert 0<=val("shape")<=val("correct")<=val("center")<=n
            assert val("shape")<=val("front")<=val("all3")<=n
            assert val("correct")<=int(t["best_correct"])
            assert 0<=val("close_sides")<=2*n
    for r,total in ((3,1214),(7,5870)):
        print("radius",r,total)
        def sm(group,k):
            return sum(int(t[k])for t in group if int(t["radius"])==r)
        assert sm(items,"n")==total
        for a in ("half","quarter","three","raw"):
            sub=[q for q in coords if q["source"]==a]
            assert sorted(map(key,sub))==sorted(map(key,items))
            for q in sub:
                v=lambda k:int(q[k])
                assert 0<=v("three_local")<=v("three")<=v("first")<=v("layer")<=v("distinct")<=v("in_frame")<=v("n")
                assert v("three_local")<=v("layer_local")<=v("local")<=v("opposed")<=v("in_frame")
                assert v("layer_local")<=v("layer")<=v("center")
            print(a,*[sm(sub,k)for k in ("in_frame","opposed","local","center","layer","layer_local","first","three","three_local")])
        for tag in ("nearest","pair","dense","alternate","best"):
            print(tag,*[sm(items,tag+"_"+k)for k in ("all3","center","correct","shape","front","close_sides","far_center")])
        print("diagonal axial ranked",*[sm(items,k)for k in ("diagonal","axial","ranked")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
