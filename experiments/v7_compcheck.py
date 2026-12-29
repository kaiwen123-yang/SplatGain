"""Independent recount of internal H maps and full-resolution external solver receipts."""
import argparse
from pathlib import Path
import os
import json
from experiments.v7_inner_check import INNER,validate_scores,summary
from experiments.v7_results import PUBLIC,read,sha,verify_group

ACTORS=("joint","pooled","outer","both","features","noexchange","local")
VERSIONS=("main","locked","adaptive","gated","surface")
TWEAKS=("mute","fixed","permute","nocross","uniform","nocolor","nophotofit","nomatch")
BIRTHS=("unfiltered","gated","calibrated","surface","photo","corroborated","tight","rare","negative")
ARMS=("protected","G","analytic",*(k+"_"+v for k in ACTORS for v in VERSIONS),
      *TWEAKS,"sharp","strong","care","untinted","noold","nonew","norigid",
      *("birth_"+k+"_"+str(j)for k in BIRTHS for j in (1,4,12)))


def external(d,root):
    inputs={t["scene"]:t for t in read(d/"object_held_inputs.csv")}
    old={t["scene"]:t for t in read(d/"object_held_external.csv")}
    full=read(d/"object_held_full.csv")
    assert len(full)==len(inputs)==len(old)==11 and set(old)==set(inputs)=={r["scene"] for r in full}
    if root:
        from experiments.v7_fullref import artifact,RUNS,TARGET
        verify_group(root,"object_full",11)
    for r in full:
        s=r["scene"]
        assert r["sensor"]==inputs[s]["native"]and r["camera"]==inputs[s]["camera"]
        assert r["width"]=="640"and r["height"]=="480"and r["writes"]=="18"
        assert all(r[k]==old[s][k]for k in ("mapper","params","camera","writes"))
        if r["valid"]=="1":
            assert r["status"]=="0"and r["exact"]=="1"and r["paired"]==r["keyframes"]=="18"
            assert len(r["field"])==64 and max(float(r[k])for k in ("max_m","max_rad"))<1.e-6
        else:
            assert r["valid"]=="0"and not r["field"]and r["keyframes"]=="0"
        if root:
            path=RUNS/"external"/s/"config"
            assert sha(path/"se2.yaml")==r["se2"]and sha(path/"okvis2.yaml")==r["okvis2"]
            rec=json.loads((RUNS/"runs"/s/"receipt.json").read_text())
            assert all(r[k]==str(v)for k,v in rec.items())
            assert sha(RUNS/"runs"/s/"stdout.log")==r["log"]
            assert bool(artifact(s))==bool(int(r["valid"]))
            info=json.loads((TARGET/"inputs"/s/"seal.json").read_text())
            assert info["sensor"]==r["sensor"]
    print("640x480",sum(int(r["valid"])for r in full),"of",len(full),"complete")


def verify(d,root):
    source={t["scene"]:t for t in read(d/"object_train_features.csv")}
    rows=read(d/"comp_inner_scores.csv")
    validate_scores(rows,INNER,ARMS)
    files=read(d/"comp_inner_maps.csv")
    maps={(t["scene"],t["arm"]):t for t in files}
    prev={(t["scene"],t["arm"]):t for t in read(d/"inner_maps.csv")}
    assert len(maps)==len(files)==len(rows)==320
    weights={}
    if root:
        from experiments.v7_competition import verify as model
        verify_group(root,"comp_inner",8)
        assert rows==[q for s in INNER for q in read(d/("comp_inner_"+s+".csv"))]
        weights={a:model(a,11)[0]["weights"]for a in ACTORS}
    elif (d/"comp_fit_models.csv").exists()and(d/"comp_local_models.csv").exists():
        weights={t["kind"]:t["weights"]for name in ("comp_fit","comp_local")
                 for t in read(d/(name+"_models.csv"))if t["seed"]=="11"}
    for s in INNER:
        if root:
            folder=root/"object_study/comp_inner/maps"/s
            records=json.loads((folder/"sealed.json").read_text())
            assert [{k:str(x)for k,x in t.items()}for t in records]==[maps[s,a]for a in ARMS]
        for a in ARMS:
            t=maps[s,a]
            assert t["source"]==source[s]["field_sha"]
            assert int(t["size"])==72+20*int(t["points"])
            assert 0<=int(t["shrunk"])<=int(t["possible"])<=int(t["opening"])
            if a in ("protected","G","analytic"):
                name={"protected":"protected","G":"joint_main","analytic":"analytic_main"}[a]
                for key in ("field","model","points","size"):
                    assert t[key]==prev[s,name][key]
            else:
                code=a.split("_")[0]
                who=code if code in ACTORS else "joint"
                assert t["model"]==maps[s,who+"_main"]["model"]
                if weights:
                    assert t["model"]==weights[who]
                if a.endswith("_locked"):
                    assert t["points"]==source[s]["candidate"]
                if a.startswith("birth_")or a.endswith(("_gated","_surface")):
                    assert int(t["points"])==int(maps[s,who+"_adaptive"]["points"])+int(t["possible"])
            if root:
                assert sha(folder/(a+".sgx"))==t["field"]
        for key in ("gated","surface"):
            assert maps[s,"joint_"+key]["field"]==maps[s,"birth_"+key+"_4"]["field"]
    summary(rows,ARMS)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--external",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    (external if opt.external else verify)(root/"results" if root else PUBLIC,root)
