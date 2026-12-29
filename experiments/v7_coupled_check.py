"""Audit the paired renewal trial against its fixed-basis endpoint controls."""
import json
import os
import argparse
from pathlib import Path
from experiments.v7_results import PUBLIC,COR,read,subset
from experiments.v7_compare import assay,SCENES

PROBES=SCENES+("1_desk","1_room",*COR)
MODES="initial proposal pair add bounded joint mix floor no_move agree risk protected".split()
GROUPS=("app","gate","open","mobile")
ARMS=[g+"_"+k for g in GROUPS for k in MODES]


def check(d,root):
    subset(d,root,"paired",PROBES,("direct","prior"),len(ARMS))
    assay(d,"paired",root)
    for m in ("direct","prior"):
        q={(r["scene"],r["arm"]):r for r in read(d/f"paired_{m}.csv")}
        previous={(r["scene"],r["arm"]):r for r in read(d/f"barrier_{m}.csv")}
        meta=read(d/f"paired_{m}_maps.csv")
        for s in PROBES:
            for g in GROUPS:
                for current,old in (("initial","origin"),("proposal","proposal")):
                    assert all(q[s,g+"_"+current][k]==previous[s,g+"_"+old][k]
                               for k in ("ok10","ok2","miss","sse","harmed","gained","obj3_hit","obj7_hit"))
            records=[t for t in meta if t["scene"]==s]
            if root:
                import numpy as np
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                folder=root/"paired"/m/"maps"/s
                records=json.loads((folder/"sealed.json").read_text())
                for g in GROUPS:
                    original=(folder/(g+"_initial.sgx")).read_bytes()
                    start=opacity(original)
                    for k in MODES:
                        value=(folder/(g+"_"+k+".sgx")).read_bytes()
                        actual=opacity(value)
                        assert replace_opacity(original,actual)==value
                        stored,=[x for x in records if x["arm"]==g+"_"+k]
                        assert stored["edits"]==int((actual!=start).sum())
                        assert stored["magnitude"]==int(abs(actual.astype(int)-start).sum())
            if records:
                assert [r["arm"]for r in records]==ARMS
                for g in GROUPS:
                    for k in ("size","source","points","pairs"):
                        assert len({r[k]for r in records if r["arm"].startswith(g+"_")})==1
        for a in ARMS:
            def diff(key,group=COR):
                return sum(int(q[s,a][key])-int(q[s,"compact"][key])for s in group)
            print(m,a,*[diff(k)for k in ("ok10","harmed","miss","close")],
                  *[sum(int(q[s,a][k])for s in SCENES)for k in ("obj3_hit","obj7_hit")],
                  *[diff(k,PROBES[:6])for k in ("ok10","ok2","miss")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
