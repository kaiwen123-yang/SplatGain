"""Cross reference depth transitions at every original centre. Readback-only, no public coordinates."""
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import argparse
import os
from experiments import v7_footprint_check as verify
from experiments.v7_results import PUBLIC,read
from experiments.v7_lineage_grid import classify,status


SOURCES={"candidate":"route_eval__enriched","strict":"reveal__strict_288"}
OLD=("candidate","network","strict")
BRANCHES=("joint","joint2","joint4","joint8","geometry8","peak8","observed8","joint8_boost")
ADD=("joint","minimum","fixed","rotate","broad","relaxed","front","rear","outside","hole","empty")
SETTINGS={
    "gap_positions":{"gap_field":{k+"__empty":tuple(k+"__"+a for a in
           ("empty","joint","tight","adaptive","wide","zero","tight_roll","wide_roll"))
          for k in ("network_joint8","network_joint8_boost","candidate_joint8","strict")}},
    "fit_positions":{"supported_field":{
        "network":("network",*(f"{k}_{step}"for k in ("network_strict","network_constrained","eight_constrained",
                  "eight_adaptive","filled_constrained","tight_adaptive","tight_constrained")for step in (6,12,24,48))),
        "candidate":("candidate","candidate_strict_24","candidate_strict_48","geometry_constrained_24","geometry_constrained_48")}},
    "finish_positions":{"finish_field":{
        k+"__source":tuple(k+"__"+t for t in ("source","area","two","half","four","local"))
           for k in ("direct","geometric","center","adaptive","tight","near","extended","filled","short")}},
    "sculpt_positions":{"sculpt_field":{k:(k,*(k+"_"+t for t in BRANCHES))for k in OLD}},
    "deposit_positions":{"deposit_field":{
       k:(k,*(k+"__"+t for t in ADD))for k in ("network","network_joint8","network_joint8_boost","candidate_joint8","strict")}},
}


def changes(records,key,baseline,reference):
    def center(t):
        return (int(t)>>2)&3
    def front(t):
        return int(t)&3==1 or (int(t)>>4)&3==1
    def clear(t):
        return int(t)&3==2 and (int(t)>>4)&3==2
    hist=Counter()
    for r,h in zip(records,reference,strict=True):
        a=r[baseline]
        b=r[key]
        before=center(a)==2
        after=center(b)==2
        hit=status(int(b))
        hist.update(dict(center_before=before,center_after=after,kept=before and after,added=after and not before,
             became_near=before and center(b)==1,became_far=before and center(b)==3,
             became_empty=before and center(b)==0,
             cleared=front(a)and clear(b),cleared_retained=front(a)and clear(b)and before and after,
             cleared_lost=front(a)and clear(b)and before and not after,
             profile_fixed=front(a)and hit,full_hit=hit,hit_old=hit and status(int(a)),
             hit_side=hit and classify(int(h["v6"]))=="side_near",
             hit_far=hit and classify(int(h["v6"]))=="center_far",
             hit_gap=hit and classify(int(h["v6"]))=="low_gap",
             exact_prior=after and status(int(h["reveal__strict_288"])),
             matched_strict=hit and status(int(h["reveal__strict_288"]))))
    assert hist["center_before"]==sum(hist[k]for k in ("kept","became_near","became_far","became_empty"))
    assert hist["center_after"]==hist["kept"]+hist["added"]
    return hist


def check(stage,d,root,save):
    design=SETTINGS[stage]
    parent={k:base for methods in design.values()for base,keys in methods.items()for k in keys}
    assert len(parent)==sum(len(keys)for methods in design.values()for keys in methods.values())
    sources={k:v for k,v in SOURCES.items()if k in parent}
    with patch.multiple(verify,STAGE=stage,DESIGN=design,PARENT=parent,SOURCES=sources):
        summaries=verify.check(d,root)
    for r in (3,7):
        rows=read(d/f"{stage}_{r}.csv")
        reference=read(d/f"lineage_{r}.csv")
        prior=read(d/f"sculpt_positions_{r}.csv")
        for a,b in zip(prior,rows,strict=True):
            for k in set(parent)&set(a):
                assert a[k]==b[k]
        for t in summaries:
            if t["radius"]!=r:
                continue
            s=t["scene"]
            ids=[j for j,a in enumerate(rows)if s=="all"or a["scene"]==s]
            stats=changes([rows[i]for i in ids],t["arm"],t["base"],[reference[i]for i in ids])
            assert stats["full_hit"]==t["hit"]and stats["hit_old"]==t["saved"]
            assert stats["matched_strict"]<=t["hit"]
            if r==3:
                assert sum(stats[k]for k in ("hit_far","hit_gap","hit_side"))==t["hit"]
            t.update(stats)
    verify.publish(d/f"{stage}_changes.csv",summaries,save)
    print(len(summaries),"transition rows")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=SETTINGS)
    p.add_argument("--live",action="store_true")
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(opt.stage,root/"results"if root else PUBLIC,root,opt.write)
