"""Counterchecks for analytic projections and real held-view effects of the interventions."""
import argparse
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,PANEL,COR,TRIALS,verify_group,read,sha,summarize,subset
from experiments.v7_compare import MIX,assay,SCENES
from experiments.v7_reveal_check import PROBES,seams
from experiments.v7_audit_choice import validate
from experiments.v7_verify import TRACKED,SUPPLIED

PROJECT="input base back repair filled old noback noholes withheld main firm soft free force limited peak size wide stiff veto dense solid dense_twice dense_thrice twice thrice wide_twice wide_thrice".split()
GENERATORS=("anchor","material","value","graph","scaled")
KINDS=("repeat","drift","echo")
MAIN=[f"{a}_{j}"for j in TRIALS for a in MIX]
ARMS=["damaged","original"]+[f"{group}_{key}"for group in GENERATORS for key in MAIN]+[
         f"{group}_{flag}"for group in ("graph","scaled")for flag in ("mute","permute","fixed")]


def projection(d,root):
    subset(d,root,"project",PROBES,("direct",),len(PROJECT))
    assay(d,"project",root)
    negatives=seams(d,root,"project",PROJECT)
    data=read(d/"project_direct_maps.csv")
    old={v["scene"]:v for v in read(d/"products_direct_maps.csv")if v["arm"]=="protected"}
    previous={(r["scene"],r["arm"]):r for r in read(d/"reveal_direct_maps.csv")}
    for s in PROBES:
        maps=[q for q in data if q["scene"]==s]
        assert [q["arm"]for q in maps]==PROJECT
        assert maps[0]["field"]==old[s]["field"]and maps[1]["field"]==previous[s,"enriched"]["field"]
        for q in maps:
            a=q["arm"]
            assert q["source"]==old[s]["field"]
            assert int(q["points"])==int(q["inputs"])+(
                 int(q["front"])if a not in ("input","old")else 0)+(
                 int(q["back"])if a not in ("input","base","old","repair","noback","withheld")else 0)+(
                 int(q["new"])if a not in ("input","base","old","back","noholes","withheld")else 0)
            assert 0<=int(q["active"])<=int(q["eligible"])<=int(q["asked"])
            assert int(q["size"])==72+20*int(q["points"])
    for a in PROJECT:
        panel=[q for q in read(d/"project_direct.csv") if q["arm"]==a and q["scene"]in SCENES]
        print(a,*[round(mean(float(r[key])for r in panel),6)for key in ("ok10_pct","ok2_pct","miss_pct","close_pct")],
          *[sum(int(r[k])for r in panel)for k in ("obj3_hit","obj7_hit")],
          *[sum(int(negatives[s,"3",a][k])for s in SCENES)for k in ("pattern_damaged","pattern_healed","flat_damaged","flat_healed")])


def recovery(d,root):
    scenes=PANEL[:16]+SUPPLIED+TRACKED
    inputs=read(d/"challenge_inputs.csv")
    assert {q["scene"]for q in inputs}==set(scenes) and len(inputs)==len(scenes)*3
    queries=read(d/"recovery_views.csv")
    fields=read(d/"recovery_maps.csv")
    writes=read(d/"recovery_writes.csv")
    cases=[(s,v)for s in scenes for v in KINDS]
    assert len(queries)==len(fields)==len(ARMS)*66 and len(writes)==len(queries)-132
    q,w=({(t["scene"],t["variant"],t["arm"]):t for t in r}for r in (queries,fields))
    assert len(q)==len(w)==len(queries)
    writer=validate(writes,cases)
    repeated={(v["scene"],v["variant"],v["arm"]):v for v in read(d/"cross_scores.csv")}
    if root:
        verify_group(root,"recovery",72)
        assert writes==[t for j in range(6)for t in read(d/f"recovery_writes_{j}.csv")]
    models={}
    for name in GENERATORS:
        for r in read(d/(name+"_training.csv")):
            models[name+"_"+r["kind"]+"_"+r["seed"]]=r["weights"]
        for flag in ("mute","permute","fixed"):
            models[name+"_"+flag]=models[name+"_joint_11"]
    proofs={(r["scene"]):r for name in ("products_direct","fresh_scores") for r in read(d/(name+".csv"))if r["arm"]=="compact"}
    for s,v in cases:
        if root:
            panel=read(root/"recovery"/v/"results"/f"panel_{s}.csv")
            assert [dict(variant=v,**r)for r in panel]==[q[s,v,a]for a in ARMS]
        damaged=q[s,v,"damaged"]
        for a in ARMS:
            table=q[s,v,a]
            rec=w[s,v,a]
            if root:
                assert sha(root/"recovery"/v/"maps"/s/(a+".sgx"))==rec["field"]
            assert int(rec["size"])==72+20*int(rec["points"])
            assert rec["model"]==models.get(a,"none")
            for k in ("views","valid","lost","edge","obj3_n","obj7_n"):
                assert table[k]==proofs[s][k]
            assert sum(int(table[k])for k in ("ok10","miss","close","distant"))==int(table["valid"])
            assert int(table["ok10"])-int(damaged["ok10"])==int(table["net"])==int(table["gained"])-int(table["harmed"])
            if a.startswith("material_"):
                before=repeated[s,v,a[9:]]
                t=writer[s,v,a]
                for k in ("n","legal","before_mm","before_deg","before_m","potential_m"):
                    assert abs(float(t[k])-float(before[k]))<1.e-4
        assert len({w[s,k,"original"]["field"]for k in KINDS})==1
    for cohort in (PANEL[:16],SUPPLIED+TRACKED):
        for v in KINDS:
            for family in GENERATORS:
                for flag in MIX:
                    arms=[family+"_"+flag+"_"+str(j)for j in TRIALS]
                    rows=[q[s,v,a]for s in cohort for a in arms]
                    summary=summarize([writer[s,v,a]for s in cohort for a in arms])
                    def delta(key):
                        return mean(float(t[key])-float(q[t["scene"],v,"damaged"][key])for t in rows)
                    print(len(cohort),v,family,flag,round(summary[0],6),round(summary[-1],5),
                          *[round(delta(k),6)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=("project","recovery"),required=True)
    p.add_argument("--live",action="store_true")
    arg=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if arg.live else None
    (projection if arg.part=="project"else recovery)(root/"results" if root else PUBLIC,root)
