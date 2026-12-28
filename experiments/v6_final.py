"""Reconcile second readout, support diagnostics and optional resident timing."""
import argparse
import os
from pathlib import Path
from experiments.v6_audit import PUBLIC,read,live,sha,recount,verify_group,PANEL,SCAN
from experiments.v5_controls import warm


def sections(d,root=None):
    if root:
        verify_group(root,"section",76)
        verify_group(root,"visibility",5)
    arms="safe fill flank combined mild strong isotropic offset analytic".split()
    for m in ("prior","direct"):
        stats=recount(d/(m+"_section.csv"),["compact",*arms])
        if root:
            live(root,"section/"+m,arms,stats)
        summaries=read(d/(m+"_edits.csv"))
        data={(r["scene"],r["arm"]):r for r in summaries}
        assert len(data)==len(summaries)==16*len(arms)
        previous={(r["scene"],r["arm"]):r for r in read(d/(m+"_surface.csv"))}
        for s in PANEL:
            for a in ("compact","safe"):
                assert all(stats[s,a][k]==previous[s,a][k]for k in ("ok10","miss","valid","sse","obj3_hit","obj7_hit"))
            if s not in PANEL[:16]:
                continue
            n=int(data[s,"safe"]["points"])
            assert len({data[s,a]["extra"]for a in ("fill","combined","strong","isotropic","mild","offset","analytic")})==1
            for a in arms:
                rec=data[s,a]
                assert rec["previous"]==data[s,"safe"]["field"]
                assert int(rec["bytes"])==72+20*int(rec["points"])
                if a!="analytic":
                    assert int(rec["points"])==n+int(rec["extra"])
                if root:
                    assert sha(root/"section"/m/"maps"/s/(a+".sgx"))==rec["field"]
    vis=read(d/"visibility.csv")
    if root:
        assert vis==[r for s in SCAN[1:]for r in read(d/("vis_"+s+".csv"))if r["arm"]!="absent"]
    learned={(r["scene"],r["arm"]):r for r in read(d/"route_scores.csv")}
    for rad,total in (("3",2330),("7",11599)):
        keys=None
        for a in ("base","route_11","safe","combined","strong"):
            rows=[r for r in vis if r["arm"]==a and r["radius"]==rad]
            def count(k):
                return sum(int(r[k])for r in rows)
            assert count("n")==total
            for s in SCAN:
                scores=learned if a=="route_11"else stats
                assert sum(int(r["shape"])for r in rows if r["scene"]==s)==int(scores[s,"compact" if a=="base" else a]["obj"+rad+"_hit"])
            this=[tuple(r[k] for k in ("scene","index","n","center3","each3","together3","twice3","together10","contrast3"))for r in rows]
            if keys is None:
                keys=this
            assert this==keys
            assert count("twice3")<=count("together3")<=count("each3")<=count("center3")<=total
            assert count("shape_same")<=count("shape_loose")<=count("shape")<=count("depth")
            print(rad,a,*[count(k) for k in ("n","each3","together3","twice3","together10","contrast3","depth","shape","shape_same","shape_loose")])


def stream(d,root):
    warm(d,root,True)
    r,=[r for r in read(d/"route_training.csv") if (r["kind"],r["seed"])==("route","11")]
    assert all(q["model"]==r["weights"]for q in read(d/"prefetch.csv"))
    learn={q["scene"]:q for q in read(d/"route_scores.csv")if q["arm"]=="route_11"}
    for x in read(d/"fast.csv"):
        ref=learn[x["scene"]]
        assert ref["valid"]==x["valid"]
        assert abs(float(ref["ok10_pct"])-float(x["ok10_pct"]))<.02


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--stream",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if a.live else None
    (stream if a.stream else sections)(root/"results" if root else PUBLIC,root)
