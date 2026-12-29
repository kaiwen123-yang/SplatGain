"""Check overlap with the original 54-reader history without changing its membership."""
import argparse
from experiments.v7_lineage_grid import items,status,classify
from experiments.v7_results import PUBLIC,read
from experiments.v7_lineage_check import publish
from experiments.v7_section_check import SETTINGS


def center(v):
    return (int(v)>>2)&3==2


def overlap(stage):
    design=SETTINGS[stage]
    names=[k for choices in design.values()for arms in choices.values()for k in arms]
    rows=[]
    for r in (3,7):
        old=read(PUBLIC/f"lineage_{r}.csv")
        shape=read(PUBLIC/f"sculpt_positions_{r}.csv")
        here=read(PUBLIC/f"{stage}_{r}.csv")
        assert len(old)==len(shape)==len(here)
        def selected(source,k):
            return {i for i,t in enumerate(source)if status(int(t[k]))}
        earlier=set().union(*(selected(old,k)for k in ("v6",*(v[0]for v in items()))))
        if r==3:
            assert len(earlier)==211
        strict=selected(old,"reveal__strict_288")
        for t,u,w in zip(old,shape,here,strict=True):
            assert all(t[k]==u[k]==w[k]for k in ("scene","view","radius","ordinal"))
        before={i for i,t in enumerate(shape)if center(t["network"])}
        four=selected(shape,"network_joint4")
        eight=selected(shape,"network_joint8")
        for name in names:
            good=selected(here,name)
            lost=before-{i for i,t in enumerate(here)if center(t[name])}
            rows.append(dict(radius=r,arm=name,n=len(old),hit=len(good),prior_union=len(earlier),
                 outside_previous=len(good-earlier),strict_common=len(good&strict),
                 common4=len(good&four),common8=len(good&eight),
                 dropped_center_from_network=len(lost),
                 dropped_original_side=sum(classify(int(old[i]["v6"]))=="side_near"for i in lost),
                 dropped_vista_new=sum(old[i]["scene"]=="vista_new"for i in lost),
                 dropped_no_pass=sum(old[i]["evidence"]=="1"for i in lost)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=SETTINGS)
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    data=overlap(opt.stage)
    publish(PUBLIC/(opt.stage+"_overlap.csv"),data,opt.write)
    print(len(data),"verified")
