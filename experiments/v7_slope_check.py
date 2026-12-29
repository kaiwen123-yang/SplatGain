"""Verify that the diagnostic arms keep the same endpoint and matched proposals."""
import os
import json
from pathlib import Path
import argparse
from experiments.v7_results import PUBLIC,read,subset,COR
from experiments.v7_partition_check import PROBES
from experiments.v7_compare import SCENES,assay

FIXED=("forward","reverse","permute","centered","zero","transverse","weak")
ARMS=("protected","enriched","joint_locked","joint_11",*FIXED,
      "soft","hard","analytic","plain","prior","split","confirmed","newonly","oldonly",
      "coupled","coupled_center","coupled_weak","coupled_care")


def verify(d,root):
    subset(d,root,"slope",PROBES,("direct","prior"),len(ARMS))
    assay(d,"slope",root)
    table=read(d/"direction.csv")
    assert len(table)==48 and not {r["scene"]for r in table}&set(COR)
    for m in ("direct","prior"):
        lines=read(d/("slope_"+m+"_maps.csv"))
        scores={(r["scene"],r["arm"]):r for r in read(d/("slope_"+m+".csv"))}
        old={(r["scene"],r["arm"]):r for r in read(d/("route_eval_"+m+".csv"))}
        for s in PROBES:
            for a in ARMS[:4]:
                assert all(scores[s,a][k]==old[s,a][k]for k in ("ok10","ok2","miss","harmed","sse","obj3_hit","obj7_hit"))
            fields=[r for r in lines if r["scene"]==s]
            stats=[r for r in table if r["scene"]==s and r["start"]==m]
            if root:
                fields=json.loads((root/"slope"/m/"maps"/s/"sealed.json").read_text())
                stats=read(d/f"direction_{m}_{s}.csv")
            if not fields:
                continue
            assert [r["arm"]for r in fields]==list(ARMS)
            direct={r["arm"]:r for r in fields}
            n=int(direct["enriched"]["points"])
            assert [r["policy"]for r in stats]==["fixed","analytic","plain","coupled"]
            for r in stats:
                assert 0<=int(r["active"])<=int(r["matched"])<=int(r["eligible"])
                assert float(r["seconds"])>0 and int(r["peak"])>0
            for a in ARMS[4:]:
                q=direct[a]
                p=int(stats[-1]["points"])if a.startswith("coupled")else n
                assert int(q["points"])==(int(direct["protected"]["points"])if a=="prior"else p)
                assert 0<=int(q["one_side"])<=int(q["edits"])<=p
                if a in ("zero","centered","coupled_center"):
                    assert int(q["one_side"])==0
                if a in ("reverse","permute","transverse","weak","zero"):
                    assert q["edits"]==direct["forward"]["edits"]
                if a in ("reverse","permute","transverse","weak"):
                    assert q["one_side"]==direct["forward"]["one_side"]
        for a in ARMS:
            def diff(k):
                return sum(int(scores[s,a][k])-int(scores[s,"compact"][k])for s in COR)
            print(m,a,*[diff(k)for k in ("ok10","harmed","miss","close")],
                    *[sum(int(scores[s,a][k])for s in SCENES)for k in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opts=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    verify(root/"results"if root else PUBLIC,root)
