"""Count thin hits on a shared clock, including unedited rays, missing depth and damage."""
from pathlib import Path
from statistics import mean
import json
from experiments.v3bd_audit import read,close
from experiments.v3ag_audit import SCENES

ROOT=Path(__file__).resolve().parents[1]/"results/v3bu"
MODES=("raw","bk_bearing","bn_direct","bs_symmetric")
BANDS=("center","small","broad")
ACT=("prior","add","restrict","delete","born","old","weak","erase","complete")


def audit():
    maps=read(ROOT/"maps.csv")
    scores=read(ROOT/"scores.csv")
    groups=read(ROOT/"summary.csv")
    fields=("mode","scene","arm")
    key=lambda q:tuple(q[k] for k in fields)
    models={key(q):q for q in maps}
    info={key(q):q for q in scores}
    assert len(maps)==len(scores)==len(info)==len(models)==432 and set(info)==set(models)
    totals={}
    for m in MODES:
        tag,variant={"raw":("v3bk","raw"),"bk_bearing":("v3bk","bearing"),"bn_direct":("v3bn","direct"),
            "bs_symmetric":("v3bs","symmetric")}[m]
        original={x["scene"]:x for x in read(ROOT.parent/tag/"scores.csv")
                  if x["mode"]==variant and x["arm"]=="au4"}
        for s in SCENES:
            ref=models[m,s,"center_prior"]
            original_record=original[s]
            data=info[m,s,"center_prior"]
            assert ref["field"]==ref["source"]==original_record["map_id"]
            for k in ("ok10_pct","ok2_pct","edge10_pct","r3_three_shape_pct","r7_three_shape_pct","psnr"):
                close(data[k],original_record[k])
            for band in BANDS:
                for a in ACT:
                    code=band+"_"+a
                    p=models[m,s,code]
                    q=info[m,s,code]
                    assert all(p[t]==ref[t] for t in ("points","sensor","poses","source","full","writes",
                                                  "used","unused","supported","proposed","bytes","placement"))
                    assert all(p[t]==q[t] for t in ("field","alias","action","band"))
                    assert q["table"]==info[m,s,p["alias"]]["table"]
                    assert p["field"]==models[m,s,p["alias"]]["field"]
                    assert int(p["used"])<=int(p["unused"])
                    assert int(p["active"])==int(ref["active"])+int(p["added"])-int(p["closed"])
                    assert int(p["registered"])==2*int(p["used"])
                    if a in ("complete","delete","restrict","erase"):
                        assert int(p["over"])==0 and float(p["max_absorption"])<=.160001
                    if a=="prior":
                        assert p["field"]==ref["field"]
                    assert all(q[k]==data[k] for k in ("valid","views","r3_count","r7_count"))
                    close((float(q["ok10_pct"])-float(data["ok10_pct"]))*int(q["valid"])/100.,q["net"])
                    assert int(q["net"])==int(q["gained"])-int(q["harmed"])
                    for size in ("3","7"):
                        close(float(q["r"+size+"_three_shape_pct"])*int(q["r"+size+"_count"])/100.,q["thin"+size])
        controls=[q for q in maps if q["mode"]==m and q["arm"]=="center_complete"]
        totals[m]={k:sum(int(q[k]) for q in controls) for k in
                     ("used","proposed","closed","added","resized","registered","defined","over","edges")}
    assert len(groups)==108
    for q in groups:
        cohort=[info[q["mode"],s,q["arm"]] for s in SCENES]
        assert sum(int(x["views"]) for x in cohort)==81
        for k in list(q)[2:]:
            if k in ("thin3","thin7","gained","harmed","net"):
                assert int(q[k])==sum(int(x[k]) for x in cohort)
            else:
                close(q[k],mean(float(x[k]) for x in cohort))
    table={}
    metrics=list(groups[0])[2:-5]
    for a in ("center_complete","center_add","center_weak","center_born","small_add","broad_add"):
        for b in (("center_prior","center_add","center_restrict","center_delete") if a=="center_complete"
                   else ("center_prior",)):
            results={}
            for k in metrics:
                cells={(m,s):float(info[m,s,a][k])-float(info[m,s,b][k]) for s in SCENES for m in MODES}
                sign=-1 if k in ("miss_pct","close_pct","mae_cm","lpips","r3_side_false_pct","r3_miss_pct","r7_miss_pct") else 1
                results[k]=dict(delta=mean(cells.values()),better=sum(sign*t>0 for t in cells.values()),
                      worse=sum(sign*t<0 for t in cells.values()),same=sum(t==0 for t in cells.values()))
            table[a+"_vs_"+b]=results
    logical=sum(int(q["views"]) for q in scores)
    actual=sum(int(q["views"]) for q in scores if q["alias"]==q["arm"])
    return dict(fields=len(models),logical=logical,rendered=actual,support=totals,comparisons=table)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),allow_nan=False,indent=2))
