"""Validate the corridor motion controls, sealed fields and split readout on the private host or offline."""
import sys
import os
from pathlib import Path
import json
from experiments.v7_cr_check import ROOT,FOLDS,read,digest,receipts,check,main as first

OTHER={"cr_pair":("cr_pair","cr_flow"),"cr_local":("cr_local","cr_patches"),"cr_edges":("cr_edges",)}
SEALED={"cr_field":("cr_field","cr_field_meta"),"cr_banks":("cr_banks","cr_bank_rgb","cr_bank_size")}


def verify_sealed(base):
    from experiments.v7_cr_field import sealed
    from experiments.v7_cr_banks import reopen
    for group,names in SEALED.items():
        info=json.loads((base/"receipts"/(group+".json")).read_text())
        assert not info["failed"]and len(info["done"])==6
        for tag,h in info["done"].items():
            f=base/"receipts"/f"{group}_{tag}.json"
            r=json.loads(f.read_text())
            assert r["exit"]==0 and digest(f)==h and digest(base/"log"/r["log"])==r["log_sha"]
            assert r["inputs"]["source"]==digest(ROOT/"experiments"/("v7_"+group+".py"))
            assert all(digest(base/k)==v for k,v in r["outputs"].items())
            if tag.startswith("grade"):
                up="build"+tag[-1]
                assert r["inputs"]["upstream"]=={up:info["done"][up]}
                assert set(r["outputs"])=={f"results/{name}_{tag[-1]}.csv"for name in names}
        for name in names:
            assert read(base/"results"/f"{name}.csv")==sum(
                    (read(base/"results"/f"{name}_{n}.csv")for n in FOLDS),[])
    for n in FOLDS:
        assert len(sealed(n))==13
        a,b,items=reopen(n)
        assert len(items)==4 and all(len(a)==r["base"]and len(b[r["arm"]])==r["support"]for r in items)


def main():
    first()
    live=bool(sys.argv[1:])
    path=Path(os.environ["SG_RUN"])/"results" if live else ROOT/"results/v7"
    if live:
        receipts(path.parent,OTHER)
        verify_sealed(path.parent)
    def rows(name):
        return read(path/(name+".csv"))
    def subset(name,n):
        return [r for r in rows(name)if int(r["fold"])==n]
    fixed={int(r["scene"][-1]):r for r in rows("return_quality_direct")if r["scene"].startswith("lap")and r["arm"]=="joint_empty"}
    shapes={"cr_pair":(5,9),"cr_local":(5,7),"cr_field":(28,7),"cr_banks":(44,7)}
    panels={k:check(rows(k),v,fixed)for k,v in shapes.items()}
    for n in FOLDS:
        a=panels["cr_pair"][n]
        b=panels["cr_field"][n]
        c=panels["cr_banks"][n]
        for arm in ("map","warp_one","both_fit","pnp","depth_fit"):
            assert a[arm,"pnp"]+a[arm,"no_pnp"]==a[arm,"all"]
        assert a["warp_one","all"]["ok10"]==int(next(v["ok10"]for v in subset("cr_rays",n)
                                                       if v["arm"]=="warp_one"and v["band"]=="all"))
        for part in ("all","near","mid","far","smooth","other","lost"):
            assert c["full_map",part]==b["full_map",part]
            assert c["kept",part]==b["active_only",part]
            for arm in ("dense_visible","sparse_visible","dense_sample","dense_surface"):
                assert len({c[arm+"_"+kind,part]["miss"]for kind in ("fill","strong","any","behind")})==1
                assert c[arm+"_any",part]["miss"]<=c["kept",part]["miss"]
        flow=subset("cr_flow",n)
        assert len(flow)==2 and flow[0]["held_tracks"]==flow[1]["held_tracks"]
        patches=subset("cr_patches",n)
        assert len(patches)==12 and all(v["frames"]==flow[0]["fitted"]for v in patches)
        for p in patches:
            assert int(p["tracks"])==sum(int(p[k])for k in ("ok10","close","distant"))
            assert 0<=int(p["ok2"])<=int(p["ok10"])
        edges=subset("cr_edges",n)
        assert len(edges)==252
        for role in ("query","writes"):
            for axis in ("u","v"):
                series={(t["band"],int(t["offset"])):int(t["edges"])for t in edges if t["axis"]==axis and t["role"]==role}
                assert len(series)==63
                for i in range(-10,11):
                    assert series["all",0]==series["all",i]==series["center",i]+series["rim",i]
        meta={x["arm"]:x for x in subset("cr_field_meta",n)}
        rgb={x["arm"]:x for x in subset("cr_bank_rgb",n)}
        sizes=subset("cr_bank_size",n)
        assert len(meta)==14 and len(rgb)==44 and len(sizes)==4
        assert all(t["channels"]==fixed[n]["channels"]for t in [*rgb.values(),*meta.values()])
        assert all(int(t["size"])==72+20*int(t["points"])for t in meta.values())
        assert meta["map"]["sse"]==rgb["map"]["sse"]==fixed[n]["sse"]
        assert meta["map"]["full_sse"]==rgb["full_map"]["sse"]
        assert meta["active_only"]["sse"]==rgb["kept"]["sse"]
        for item in sizes:
            assert item["old"]==meta["map"]["size"] and item["base"]==meta["map"]["active"]
            assert int(item["size"])==int(item["old"])-4==148+20*(int(item["base"])+int(item["support"]))
    print("checked",sum(len(x)for a in panels.values()for x in a.values()),"motion and map rows, 39 fields and 12 two-bank maps")


if __name__=="__main__":
    main()
