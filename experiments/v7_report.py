"""Build the offline evidence browser from checked public counters only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean,median

ROOT=Path(__file__).resolve().parents[1]
V7=ROOT/"results/v7"
V6=ROOT/"results/v6"
LAPS=("lap1","lap2","lap3")
SEEDS=("11","29","47")
SCENES=("vista","vista_new","vista_b3","office")
EXTRA=("bike","wing","fan","2_flowerbouquet","3_structure_texture_far","3_teddy")
NETS=("joint","pooled","outer","both")


def rows(path):
    with path.open(encoding="utf8",newline="")as f:
        return list(csv.DictReader(f))


def profiles():
    stages=rows(V7/"trace.csv")
    poses=rows(V7/"parallax.csv")
    rays=rows(V7/"rays.csv")
    op=rows(V7/"opacity.csv")
    solid=rows(V7/"clearance.csv")
    color=rows(V7/"contrast.csv")
    out={}
    for r in (3,7):
        for s in ("all",*SCENES):
            def total(src,k,**args):
                return sum(int(q[k])for q in src if (q["scene"]==s or s=="all")and int(q["radius"])==r and
                           all(q[a]==b for a,b in args.items()))
            key=f"{r}_{s}"
            count=total(stages,"n")
            assert count==total(poses,"n")
            if not count:
                continue
            data=dict(n=count,close=total(poses,"close"),opposite=total(poses,"opposite"),
                      both=total(poses,"both"),local=total(poses,"local"),
                      available=total(poses,"available"),raw=total(poses,"correct"))
            data["stages"]=[total(stages,"joint_"+k)for k in ("ridge","center","one","two","unique")]
            data["blocked"]=[total(op,k,role="flank")for k in ("count","wrong","occluded","lacking","mixed")]
            data["center"]=[total(op,k,role="center")for k in ("count","wrong","occluded","lacking","mixed")]
            data["maps"]=[[total(rays,k,arm=arm)for k in ("center","sides","depth","gap","shape")]
                         for arm in ("compact","safe","axis","fill","twice","max_weight","median","candidate")]
            data["passage"]=[total(solid,"all_"+k)for k in ("insufficient","no_pass","one","both_free","conflict")]
            assert sum(data["passage"][:4])==count
            data["rgb"]=[total(color,k)for k in ("weak","weak_no_free","control_weak","control_n","best_shift","best_point")]
            out[key]=data
    return out


def lifecycle():
    sources=[("v6",V6,"{m}_pair",["compact","aligned","pooled","outside"]),
             ("A",V7,"causemap_{m}",["compact",*NETS]),
             ("B",V7,"veto_{m}",["compact",*NETS]),
             ("C",V7,"actionmap_{m}",["compact",*NETS]),
             ("D",V7,"world_{m}",["compact",*NETS]),
             ("E",V7,"decision_{m}",["compact",*NETS]),
             ("F",V7,"visible_{m}",["compact",*NETS]),
             ("Fs",V7,"rescaled_{m}",["compact",*NETS]),
             ("app",V7,"products_{m}",["compact","protected","links","light"])]
    output={}
    for code,base,name,arms in sources:
        output[code]={}
        for mode in ("direct","prior"):
            raw=rows(base/(name.format(m=mode)+".csv"))
            records={}
            for key in arms:
                values={}
                for j in (("11",)if key=="compact"or code=="app"else SEEDS):
                    a=key if key=="compact"or code=="app"else key+"_"+j
                    inputs=[q for q in raw if q["arm"]==a]
                    visits=[next(q for q in inputs if q["scene"]==s)for s in LAPS]
                    assert len(inputs)==19
                    values[j]=dict(visits=[[int(t[k])for k in ("gained","harmed","net","miss","close","valid")]for t in visits],
                           obj=[sum(int(t[k])for t in inputs)for k in ("obj3_hit","obj7_hit")])
                records[key]=values
            output[code][mode]=records
    return output


def confusion():
    result={}
    for code,file in (("A","causes"),("B","anchor_causes"),("C","choice_causes"),("D","material_causes"),
                     ("E","value_causes"),("F","graph_causes"),("Fs","scaled_causes")):
        data=rows(V7/(file+".csv"))
        chart={}
        for a in NETS:
            chart[a]={}
            for seed in SEEDS:
                g=[q for q in data if q["variant"]=="mix4" and q["arm"]==a+"_"+seed]
                assert len(g)==16
                matrix=[sum(int(q["n"+str(i)+str(j)])for q in g)for i in range(4)for j in range(4)]
                assert sum(matrix)==29020
                chart[a][seed]=dict(matrix=matrix,mm=round(mean(float(q["after_mm"])for q in g),6))
        result[code]=chart
    return result


def generalization():
    data=rows(V7/"fresh_scores.csv")
    out={}
    for s in EXTRA:
        group={}
        for a in ("go","compact","v6","geometry",*NETS,"links","light","adaptive"):
            selected=[r for r in data if r["scene"]==s and r["arm"].split("_")[0]==a]
            assert len(selected)==(3 if a in NETS else 1)
            group[a]=[round(mean(float(r[k])for r in selected),7) for k in (
                "ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips",
                "obj3_hit","obj3_n","obj7_hit","obj7_n")]
        out[s]=group
    return out


def clocks():
    out={}
    for key in ("cold","sprint","complete","independent","isolated","quiet"):
        file=V7/(key+"_maps.csv")
        if not file.exists():
            continue
        table=rows(V7/(key+"_batch.csv"))
        stats=rows(file)
        out[key]={}
        for a in dict.fromkeys(q["arm"] for q in table):
            group=[q for q in table if q["arm"]==a]
            assert len(group)==12
            rounds=[]
            separate=key in ("independent","quiet")
            for j in range(3):
                sub=[q for q in group if int(q["rep"])==j]
                assert len(sub)==4
                if separate:
                    duration=sum(float(q["process_s"])for q in sub)
                else:
                    assert len({q["batch_s"]for q in sub})==1
                    duration=float(sub[0]["batch_s"])
                rounds.append([round(duration,6),max(float(q["peak_mib"])for q in sub),max(int(q["other"]) for q in sub)])
            if separate:
                total=sum(median(float(q["process_s"])for q in group if q["scene"]==s)for s in {q["scene"]for q in group})
            else:
                total=median(t[0]for t in rounds)
            t=[q for q in stats if q["arm"].startswith(a+"_")]
            assert len(t)==12
            by_scene=[]
            for s in ("all","1_desk","1_desk2","1_xyz","1_room"):
                by_scene.append([round(mean(float(v[k]) for v in t if s=="all"or v["scene"]==s),7)
                                 for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","mae_cm","psnr","ssim","lpips")])
            out[key][a]=dict(seconds=round(total,6),runs=rounds,quality=by_scene)
    return out


def main(check=False):
    from experiments.v7_reviewdata import reviewed
    from experiments.v7_twostage_data import optics
    payload=dict(profiles=profiles(),motion=confusion(),maps=lifecycle(),fresh=generalization(),times=clocks(),
                 **reviewed(V7,rows),**optics(V7,rows))
    # Every method in each optical panel is defined on the same four scenes.
    # Store identifiers once, keeping the exact numbers and original ordering.
    for group in payload["optical"].values():
        for key,series in group.items():
            order=tuple(next(iter(series.values())))
            assert len(order)==4 and all(tuple(rows)==order for rows in series.values())
            group[key]=[order,{name:list(row.values())for name,row in series.items()}]
    body=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "<" not in body and "http" not in body
    template=(ROOT/"docs/v7_evidence.template.html").read_text(encoding="utf8")
    assert template.count("@@EVIDENCE@@")==1
    content=template.replace("@@EVIDENCE@@",body).encode("utf8")
    assert len(content)<900000
    path=V7/"evidence.html"
    if check:
        assert path.read_bytes()==content
    else:
        path.write_bytes(content)
    print(path.name,len(content),"bytes",list(payload["times"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    main(cli.parse_args().check)
