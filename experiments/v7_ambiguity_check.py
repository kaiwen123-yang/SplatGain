"""Recount target-support ambiguity, with nonlocalizing cameras excluded from the diagnostic only."""
import argparse
from pathlib import Path
import os
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import SCENES
from experiments.v7_results import PUBLIC,read,verify_group,COR

METHODS=("compact","protected","joint_11","posterior_care","gate")
GROUPS=("all","ok","miss","near","far","damage","rescue","new_front","harm_from_protected","heal_from_protected")


def check(d,root):
    records=read(d/"ambiguity.csv")
    index={(t["start"],t["scene"],t["arm"],t["subset"]):t for t in records}
    assert len(index)==len(records)==2*len(PROBES)*len(METHODS)*len(GROUPS)
    if root:
        verify_group(root,"aligned_rays",18)
        assert records==[t for m in ("direct","prior")for s in PROBES for t in read(d/f"aligned_rays_{m}_{s}.csv")]
    for m in ("direct","prior"):
        info={t["scene"]:t for t in read(d/("route_eval_"+m+".csv"))if t["arm"]=="compact"}
        for s in PROBES:
            orig=index[m,s,"compact","all"]
            for a in METHODS:
                rows={k:index[m,s,a,k]for k in GROUPS}
                assert all(rows["all"][k]==orig[k]for k in orig if k.startswith("target_")and k!="target_only")
                def value(v,key="sample"):
                    return int(rows[v][key])
                assert value("ok")-int(index[m,s,"compact","ok"]["sample"])==value("rescue")-value("damage")
                assert value("ok")-int(index[m,s,"protected","ok"]["sample"])==value("heal_from_protected")-value("harm_from_protected")
                for subset in GROUPS:
                    n=value(subset)
                    assert 0<=n<=value("all")
                    q=rows[subset]
                    assert all(q[k]==info[s][k]for k in ("views","lost"))
                    for side in ("target","field"):
                        assert sum(int(q[side+"_"+k])for k in ("absent","single","both"))==n
                        assert int(q[side+"_centre_both"])<=int(q[side+"_both"])
                    assert int(q["dual"])+int(q["target_only"])<=int(q["target_both"])
                    assert int(q["dual"])+int(q["phantom_only"])<=int(q["field_both"])
                for f in orig:
                    if f not in ("scene","arm","views","lost","start","subset"):
                        assert value("all",f)==sum(value(k,f)for k in ("ok","miss","near","far"))
        for tag,scenes in (("corridor",COR),("objects",SCENES),("TUM",("1_desk","1_room"))):
            for a in METHODS:
                for subset in ("all","near","miss","harm_from_protected","heal_from_protected"):
                    def count(key):
                        return sum(int(index[m,s,a,subset][key])for s in scenes)
                    n=count("sample")
                    if n:
                        print(m,tag,a,subset,n,*[round(100.*count(k)/n,3)for k in
                             ("target_both","target_absent","field_both","dual","target_only","field_clear")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
