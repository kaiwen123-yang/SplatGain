"""Audit whether a section survived the field change, with a stronger and a weaker precision test."""
import argparse
import os
from collections import Counter
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_compare import SCENES
from experiments.v7_virtual_check import table
from experiments.v7_lineage_grid import status,classify
from experiments.v7_lineage_check import counts,publish,CRITERIA

STAGE="footprint"
DESIGN={"moment_field":{
    "strict":("strict","strict_twice_duplicate","strict_every_duplicate","strict_twice_area",
              "strict_twice_two","strict_four","strict_peak","strict_small","merge_twice"),
    "network":("network","network_twice_duplicate","network_twice_two","network_every_two","network_small"),
    "rgbd":("rgbd","rgbd_twice_duplicate","rgbd_twice_two"),
    "candidate":("candidate","candidate_twice_duplicate","candidate_twice_two")},
    "contour_field":{"strict":("twice_thick","learned_thick","half_thick","shuffled_thick")}}
PARENT={k:base for item in DESIGN.values()for base,arms in item.items()for k in arms}
SOURCES={"strict":"reveal__strict_288","rgbd":"reveal__rgbd_288","candidate":"route_eval__enriched"}
assert sum(len(v)for x in DESIGN.values()for v in x.values())==len(PARENT)


def check(d,root):
    ref={kind:table(read(d/f"assay_{kind}.csv"))for kind in DESIGN}
    results=[]
    if root:
        verify_group(root,STAGE,4)
    for r,n in ((3,1214),(7,5870)):
        original=read(d/f"lineage_{r}.csv")
        rows=read(d/f"{STAGE}_{r}.csv")
        assert len(rows)==len(original)==n
        if root:
            assert rows==[t for s in SCENES for t in read(d/f"{STAGE}_{r}_{s}.csv")]
        for a,b in zip(original,rows,strict=True):
            assert all(a[k]==b[k]for k in ("scene","view","ordinal","radius"))
            for key,history in SOURCES.items():
                assert b[key]==a[history],(key,a["scene"])
            for key in PARENT:
                bits=int(b[key+"_band"])
                assert 0<=bits<32
                assert bool(bits&4)==status(int(b[key]))
                assert not bits&1 or bits&2
                assert not bits&2 or bits&4
                assert not bits&4 or bits&8
                assert not bits&16 or bits&4
        for s in ("all",*SCENES):
            ids=[i for i,t in enumerate(rows)if s=="all"or t["scene"]==s]
            group=[rows[i]for i in ids]
            for kind,methods in DESIGN.items():
                for base,names in methods.items():
                    before={i for i in ids if status(int(rows[i][base]))}
                    for name in names:
                        count=counts(group,name)
                        if s!="all":
                            assert all(count[key]==int(ref[kind][s,name][f"r{r}_{key}"])for key in CRITERIA)
                        after={i for i in ids if status(int(rows[i][name]))}
                        both=before&after
                        cause=Counter(classify(int(original[i]["v6"]))for i in after)
                        band=[sum(bool(int(v[name+"_band"])&(1<<j))for v in group)for j in range(5)]
                        assert band[2]==len(after)
                        results.append(dict(scene=s,radius=r,arm=name,base=base,n=len(ids),start=len(before),
                                hit=len(after),saved=len(both),new=len(after-before),lost=len(before-after),
                                at2=band[0],at5=band[1],at12=band[3],gap15=band[4],
                                center_far=cause["center_far"],side_near=cause["side_near"],gap=cause["low_gap"],
                                initial_hit=cause["hit"]))
                        if s=="all":
                            print(r,name,len(before),len(both),len(after-before),len(before-after),*band,
                                  cause["center_far"],cause["side_near"],cause["low_gap"])
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    folder=root/"results"if root else PUBLIC
    rows=check(folder,root)
    publish(folder/"footprint_changes.csv",rows,opt.write)
