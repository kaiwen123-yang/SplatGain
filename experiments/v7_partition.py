"""Trace the delivered G model by whole-map interventions with a single coordinate codebook."""
import os
import sys
import json
import numpy as np
from experiments.v7_map import ROOT,queue,score,sha,Seal,PRIVATE
from experiments.v7_trace import SCENES
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_lock import opacity

STAGE="partition"
PROBES=(*SCENES,"1_desk","1_room",*PRIVATE)
ARMS=tuple("set"+str(j)for j in range(8))+("only_rear","only_holes","only_birth",
            "old_rear","old_holes","old_birth","all_no_rear","all_no_holes","all_no_birth")


def load(s,m):
    d=ROOT/"route_eval"/m/"maps"/s
    records={q["arm"]:q for q in json.loads((d/"sealed.json").read_text())}
    def read(a):
        f=d/(a+".sgx")
        assert sha(f)==records[a]["field"]
        return f.read_bytes()
    initial=read("origin")
    final=read("proposed")
    x,y=opacity(initial),opacity(final)
    assert replace_opacity(initial,y)==final
    meta=json.loads((ROOT/"route"/m/s/"seal.json").read_text())
    g=meta["base"]
    added=records["joint_11"]["points"]-meta["points"]
    moved=len(x)-records["joint_11"]["points"]
    assert g==records["protected"]["points"]and meta["points"]==records["enriched"]["points"]
    assert records["joint_11"]["source"]==meta["packet"]
    assert 0<=moved<=g and added>=0 and not x[g:].any()
    pieces=(g+moved,meta["front"],meta["rear"],meta["holes"],added)
    assert sum(pieces)==len(x)
    # All old positions and their displaced versions occupy the same decision group.
    kinds=np.repeat(np.arange(5,dtype="u1"),pieces)
    return initial,x,y,kinds,records["origin"]["field"],records["proposed"]["field"]


def groups():
    for i in range(8):
        yield "set"+str(i),[bool(i&1),bool(i&2),*([bool(i&4)]*3)]
    for mode in ("only","old","all_no"):
        for j,k in enumerate(("rear","holes","birth")):
            yield mode+"_"+k,[mode!="only",mode=="all_no",*[(a==j)^(mode=="all_no")for a in range(3)]]


def build(s,m):
    initial,x,y,kinds,h0,h1=load(s,m)
    collector=Seal(STAGE,s,m)
    for a,flags in groups():
        on=np.array(flags,dtype=bool)[kinds]
        values=np.where(on,y,x)
        raw=replace_opacity(initial,values)
        collector.put(a,raw,origin=h0,target=h1,events=int(np.count_nonzero(values!=x)),
                      **{f"active{i}":int(np.count_nonzero((values>0)&(kinds==i)))for i in range(5)})
        print(s,m,a,int(on.sum()))
    collector.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            assert task=="score"
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"route_eval",76)
        queue(STAGE,"v7_partition",ARMS,scenes=PROBES,workers=3)
