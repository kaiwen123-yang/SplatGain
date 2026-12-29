"""Audit fixed-basis tests, honest readout differences, and all monotone corrections."""
import argparse
import os
from pathlib import Path
from experiments.v7_results import PUBLIC,PANEL,COR,read,maps
from experiments.v7_compare import assay

GROUPS=("app","gate","mobile","open","native")
VARIANTS=("origin","proposal","coverage","ten","two")
BARRIER=tuple(f"{g}_{k}"for g in GROUPS for k in VARIANTS)
LOCKED=tuple(f"{g}_{k}"for g in GROUPS[:4]for k in VARIANTS[-2:])


def stages(d,root,group):
    arms=BARRIER if group=="barrier"else LOCKED
    maps(d,root,group,arms)
    assay(d,group,root)
    path="barrier_checks"if group=="barrier"else "withdraw"
    rows=read(d/(path+".csv"))
    if root:
        assert rows==[q for m in ("direct","prior")for s in PANEL for q in read(d/f"{path}_{m}_{s}.csv")]
    for m in ("direct","prior"):
        rates={(t["scene"],t["arm"]):t for t in read(d/(group+"_"+m+".csv"))}
        meta={(t["scene"],t["arm"]):t for t in read(d/(group+"_"+m+"_maps.csv"))}
        original={(q["scene"],q["arm"]):q for q in read(d/("barrier_"+m+"_maps.csv"))}
        first={(q["scene"],q["arm"]):q for q in read(d/("barrier_"+m+".csv"))}
        for s in PANEL:
            if s not in COR:
                for a in arms:
                    q=meta[s,a]
                    if group=="locked":
                        assert q["source"]==original[s,a]["field"]and q["basis"]==original[s,a.split("_")[0]+"_origin"]["field"]
                    else:
                        t=original[s,a.split("_")[0]+"_origin"]
                        assert all(t[k]==q[k]for k in ("points","size","start_n","split","source"))
            if root:
                from splatgain.v7_lock import opacity
                from splatgain.v7_barrier import replace_opacity
                import numpy as np
                folder=root/"barrier"/m/"maps"/s
                for a in arms:
                    ref=a.split("_")[0]+"_origin"
                    base=(folder/(ref+".sgx")).read_bytes()
                    old=opacity(base)
                    edited=(root/group/m/"maps"/s/(a+".sgx")).read_bytes()
                    actual=opacity(edited)
                    assert edited==replace_opacity(base,actual)
                    if group=="locked":
                        previous=opacity((folder/(a+".sgx")).read_bytes())
                        assert np.all((old==actual)|(actual==previous))
                    else:
                        proposal=opacity((folder/(a.split("_")[0]+"_proposal.sgx")).read_bytes())
                        assert ((actual>=np.minimum(proposal,old))&(actual<=np.maximum(proposal,old))).all()
            for a in arms:
                q=[v for v in rows if (v["mode"],v["scene"],v["arm"])==(m,s,a)]
                assert q
                if group=="locked":
                    assert [int(t["iteration"])for t in q]==list(range(len(q)))
                    assert int(q[-1]["violations"])==0 and int(q[-1]["reverted"])==0
                    assert sum(int(r["reverted"])for r in q)==int(q[0]["initial_edits"])-int(q[-1]["final_edits"])
                    assert all(int(r["violations"])==sum(int(r[k])for k in ("origin_disagrees","final_disagrees","full_break"))for r in q)
                else:
                    assert len(q)==1
                    t=q[0]
                    assert int(t["lost_valid"])<=int(t["lost_all"])<=int(t["base"])
                    assert int(t["lost_two"])<=int(t["base"])and int(t["lost_ten"])<=int(t["base"])
                    assert int(t["protected"])<=int(t["touched"])
                    if a.endswith("origin"):
                        assert int(t["changed"])==int(t["byte_magnitude"])==0
        for a in arms:
            series=[r for r in rows if r["mode"]==m and r["arm"]==a]
            total=lambda k:sum(int(z[k]) for z in series)
            stats=[total(k)for k in ("lost_all","lost_valid","lost_ten","lost_two","changed")] if group=="barrier"else [
                total(k)for k in ("violations","origin_disagrees","final_disagrees","full_break","early_replays","reverted")]+[
                sum(int(z["initial_edits"])for z in series if z["iteration"]=="0")]
            def diff(key,cohort,ref):
                return sum(int(rates[s,a][key])-int(first[s,ref][key])for s in cohort)
            print(group,m,a,*stats,"queries",
                  *[diff(k,COR,"compact") for k in ("ok10","harmed","miss","close")],
                  *[diff(k,COR,a.split("_")[0]+"_origin")for k in ("ok10","miss")],
                  *[diff(k,PANEL[:16],a.split("_")[0]+"_origin")for k in ("ok10","miss")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--part",choices=("barrier","locked"),required=True)
    cli.add_argument("--live",action="store_true")
    arg=cli.parse_args()
    root=Path(os.environ["SG_RUN"]) if arg.live else None
    stages(root/"results" if root else PUBLIC,root,arg.part)
