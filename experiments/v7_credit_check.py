"""Reconcile per-ray allocation with endpoint utility and exact signed edit amount controls."""
import argparse
import json
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,PANEL,COR,read,maps
from experiments.v7_compare import assay

BASE=("app","gate","open","mobile")
TYPES=("origin","proposal","net","shuffled","forward","reverse","risk","soft","restore","consensus")
ARMS=tuple(g+"_"+a for g in BASE for a in TYPES)


def check(d,root=None):
    maps(d,root,"credit",ARMS)
    assay(d,"credit",root)
    files=read(d/"credit_audit.csv")
    assert len(files)==len({(r["scene"],r["mode"],r["group"])for r in files})==152
    if root:
        assert files==[q for m in ("direct","prior")for s in PANEL for q in read(d/f"credit_audit_{m}_{s}.csv")]
    for q in files:
        assert 0<=int(q["overflow"])<=int(q["events"])
        err=max(abs(float(q[k])-float(q["net"]))for k in ("forward","reverse","mean"))
        assert abs(err-float(q["worst"]))<1.e-5 and err<=max(.05,int(q["events"])*5.e-5)
    print("maximum error per affected write",max(float(q["worst"])/max(1,int(q["events"]))for q in files))
    for m in ("direct","prior"):
        rates={(q["scene"],q["arm"]):q for q in read(d/("credit_"+m+".csv"))}
        prev={(q["scene"],q["arm"]):q for q in read(d/("barrier_"+m+".csv"))}
        fields=read(d/("credit_"+m+"_maps.csv"))
        for s in PANEL:
            if root:
                import numpy as np
                from splatgain.v7_lock import opacity
                dest=root/"credit"/m/"maps"/s
                table={q["arm"]:q for q in json.loads((dest/"sealed.json").read_text())}
                original={q["arm"]:q for q in json.loads((root/"barrier"/m/"maps"/s/"sealed.json").read_text())}
            else:
                if s in COR:
                    continue
                table={q["arm"]:q for q in fields if q["scene"]==s}
                original={q["arm"]:q for q in read(d/("barrier_"+m+"_maps.csv"))if q["scene"]==s}
            for label in BASE:
                name=lambda key:label+"_"+key
                for a in ("origin","proposal"):
                    assert table[name(a)]["field"]==original[name(a)]["field"]
                    assert all(rates[s,name(a)][k]==prev[s,name(a)][k]for k in ("ok10","valid","miss","close","sse","obj3_hit"))
                for k in ("edits","magnitude"):
                    assert table[name("net")][k]==table[name("shuffled")][k]
                if root:
                    def op(a):
                        return opacity((dest/(name(a)+".sgx")).read_bytes()).astype(int)
                    u=op("origin")
                    assert np.array_equal(np.sort(op("net")-u),np.sort(op("shuffled")-u))
        for a in ARMS:
            print(m,a,*[sum(int(rates[s,a][k])-int(rates[s,"compact"][k])for s in COR)for k in
                ("ok10","harmed","miss","close")],*[sum(int(rates[s,a][k])-int(rates[s,"compact"][k])for s in PANEL[:16])
                for k in ("ok10","ok2","miss")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    check(root/"results"if root else PUBLIC,root)
