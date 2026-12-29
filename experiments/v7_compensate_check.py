"""Paired signed interventions and the K visibility trace are separate, independently reproducible outputs."""
import argparse
import json
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,read,subset,COR,verify_group
from experiments.v7_compare import SCENES,assay
from experiments.v7_partition_check import PROBES

BASES=("gate_reference","gate_stable","prior_stable")
METHODS=("reference","merged","two","consistent","reliable","exact","soft","raise_only","lower_only","fill","shuffle")
ARMS=tuple(k+"_"+v for k in BASES for v in METHODS)


def trace(d,root):
    rows=read(d/"k_trace.csv")
    first=[q for q in read(d/"virtual_parallax.csv")if q["source"]=="half"]
    if root:
        verify_group(root,"k_trace",4)
        assert rows==[r for s in SCENES for r in read(d/f"k_trace_{s}.csv")]
    assert len(rows)==len(first)==42
    for q,t in zip(rows,first,strict=True):
        assert all(q[k]==t[k]for k in ("scene","view","radius","n","local"))
        chain=("n","local","selected_center","selected_all","supported","correct_choice","pass_center",
              "pass_sides","grid","selected_direction_or_other")
        counts=[int(q[name])for name in chain]
        assert counts==sorted(counts,reverse=True)and counts[-1]>=0
        assert int(q["selected_center"])>=int(q["any_selected_direction"])>=counts[-1]
    for r,n in ((3,1214),(7,5870)):
        values=[sum(int(q[k])for q in rows if int(q["radius"])==r)for k in chain]
        assert values[0]==n
        print("trace",r,*values)


def compare(d,root):
    subset(d,root,"compensation",PROBES,("direct","prior"),len(ARMS))
    assay(d,"compensation",root)
    for m in ("direct","prior"):
        readout={(r["scene"],r["arm"]):r for r in read(d/f"compensation_{m}.csv")}
        original={(r["scene"],r["arm"]):r for r in read(d/f"reconfirm_{m}.csv")}
        entries=read(d/f"compensation_{m}_maps.csv")
        for s in PROBES:
            records=[q for q in entries if q["scene"]==s]
            if root:
                import numpy as np
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                dest=root/"compensation"/m/"maps"/s
                records=json.loads((dest/"sealed.json").read_text())
            if records:
                assert tuple(q["arm"]for q in records)==ARMS
            info={r["arm"]:r for r in records}
            for tag in BASES:
                name=tag+"_reference"
                q=readout[s,name]
                assert all(q[k]==original[s,tag][k]for k in ("sse","miss","ok10","harmed","ok2","close","obj3_hit"))
                if not records:
                    continue
                assert info[name]["field"]==info[name]["origin"]
                assert info[tag+"_reliable"]["amount"]==info[tag+"_shuffle"]["amount"]
                assert int(info[tag+"_lower_only"]["more"])==int(info[tag+"_raise_only"]["less"])==0
                assert int(info[tag+"_fill"]["less"])==0
                if root:
                    before=(dest/(name+".sgx")).read_bytes()
                    peaks=opacity(before)
                    for k in METHODS:
                        f=tag+"_"+k
                        raw=(dest/(f+".sgx")).read_bytes()
                        val=opacity(raw)
                        assert replace_opacity(before,val)==raw
                        assert int((val<peaks).sum())==int(info[f]["less"])
                        assert int((val>peaks).sum())==int(info[f]["more"])
                        assert int(val.sum())==int(info[f]["amount"])
                        if k=="reliable":
                            histogram=np.bincount(val,minlength=256)
                        if k=="shuffle":
                            np.testing.assert_array_equal(histogram,np.bincount(val,minlength=256))
        for a in ARMS:
            def diff(k):
                return sum(int(readout[s,a][k])-int(readout[s,"compact"][k])for s in COR)
            print(m,a,*[diff(k)for k in ("ok10","harmed","miss","close","new_front")],
                  *[sum(int(readout[s,a][k])for s in SCENES)for k in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--maps",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    folder=root/"results"if root else PUBLIC
    trace(folder,root)
    if opt.maps:
        compare(folder,root)
