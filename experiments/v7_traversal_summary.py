"""Match the two before maps, two schedules and the original protected control at identical query masks."""
import argparse
from experiments.v7_results import PUBLIC,read,COR
from experiments.v7_loss_cross_check import INPUTS,check
from experiments.v7_virtual_check import table
from experiments.v7_lineage_check import publish

DIRECT={"before":"joint_empty","open":"joint_open","insert":"joint_tight",
        "fit18":"joint_fitted","finish18":"joint_finish"}
KEYS=("valid","views","ok10","ok2","close","miss")


def build():
    check(PUBLIC,None)
    data=read(PUBLIC/"loss_cross.csv")
    contrasts=[]
    for m in ("direct","prior"):
        reference=table(read(PUBLIC/f"return_quality_{m}.csv"))
        r=table([q for q in data if q["mode"]==m])
        for s in COR:
            for k,label in DIRECT.items():
                assert all(r[s,k][key]==reference[s,label][key]for key in KEYS)
                assert r[s,k]["harm"]==reference[s,label]["self_harm"]
                assert r[s,k]["fix"]==reference[s,label]["self_fix"]
        for group in ("all",*COR):
            scenes=COR if group=="all"else (group,)
            for a in INPUTS:
                def sm(k,name=a):
                    return sum(int(r[s,name][k])for s in scenes)
                def protected(k):
                    return sum(int(reference[s,"anchor"][k])for s in scenes)
                assert sm("valid")==protected("valid")and sm("views")==protected("views")
                q=dict(mode=m,scene=group,arm=a,valid=sm("valid"),views=sm("views"))
                for key in ("ok10","ok2","miss","close"):
                    q[key]=sm(key)
                    q[key+"_pct"]=100.*sm(key)/sm("valid")
                    q[key+"_vs_before"]=sm(key)-sm(key,"before")
                    q[key+"_vs_protected"]=sm(key)-protected(key)
                for name in ("harm","fix","new_close","reduced_close","new_miss","reduced_miss",
                             "harm_close","harm_miss","harm_fine","fix_fine","edge_loss"):
                    q[name+"_vs_before"]=sm(name)
                contrasts.append(q)
    return contrasts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    values=build()
    assert len(values)==96
    publish(PUBLIC/"traversal_changes.csv",values,opt.write)
    print("verified",len(values),"paired controls and 30 overlapping readouts")
