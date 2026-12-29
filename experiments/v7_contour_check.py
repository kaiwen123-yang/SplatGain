"""Read back actual fields, preserve exposure denominators, distinguish geometry and colour-only changes."""
import math
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v7_results import read,sha,verify_group,PUBLIC
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE
from experiments.v7_contour_grid import STAGE,ARMS,TINT
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores


def basis(d,root):
    data=table(read(d/"contour_basis.csv"))
    maps=table(read(d/"contour_basis_maps.csv"))
    assert len(maps)==32 and len(data)==24
    inputs={q["scene"]:q for q in read(d/"object_train_features.csv")}
    if root:
        verify_group(root,"contour_basis",4)
    for s in PLACE:
        h=inputs[s]["protected_sha"]
        assert maps[s,"source"]["field"]==h
        if root:
            folder=root/"contour_bank"/s
            assert read(d/f"contour_basis_{s}.csv")==[q for (k,a),q in data.items()if k==s]
            records=json.loads((folder/"sealed.json").read_text())
            assert [q for (k,a),q in maps.items()if k==s]==[{k:str(v)for k,v in r.items()}for r in records]
            assert all(sha(folder/(r["arm"]+".sgx"))==r["field"]for r in records)
        for name in ("rgbd","strict"):
            elapsed=0.
            for j in (48,144,288):
                key=s,name+"_"+str(j)
                item=data[key];m=maps[key]
                assert m["source"]==h and m["points"]==item["points"]==maps[s,"enriched"]["points"]
                assert int(item["step"])==j and math.isfinite(float(item["loss"]))
                assert int(m["size"])==72+20*int(item["points"])and float(m["elapsed"])>elapsed
                elapsed=float(m["elapsed"])
    print("basis",len(maps),len(data))


def actual(d,root):
    if root:
        verify_group(root,STAGE,16)
        verify_group(root,"assay_"+STAGE,4)
    changes=table(read(d/f"{STAGE}_edits.csv"))
    fixed=table(read(d/f"assay_{STAGE}.csv"))
    assert len(changes)==8*(len(ARMS)-6)and len(fixed)==4*(len(ARMS)+4)
    derived=table(read(d/"riskblend_direct.csv"))
    shadow=table(read(d/"contour_basis_maps.csv"))
    ref,=[q["weights"]for q in read(d/"interdependent_11_models.csv")if q["kind"]=="joint"]
    for mode,scenes in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{STAGE}_{mode}_maps.csv"))
        scores=read(d/f"{STAGE}_{mode}.csv")
        items=validate_scores(scores,scenes,ARMS)if mode=="inner"else table(scores)
        assert len(fields)==4*len(ARMS)and len(items)==4*(len(ARMS)+int(mode=="direct"))
        for s in scenes:
            n=int(fields[s,"rgbd"]["points"])
            if root:
                path=root/STAGE/mode/"maps"/s
                loaded=json.loads((path/"sealed.json").read_text())
                assert [r["arm"]for r in loaded]==list(ARMS)
                assert all(sha(path/(r["arm"]+".sgx"))==r["field"]==fields[s,r["arm"]]["field"]for r in loaded)
                src=root/STAGE/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{STAGE}_inner_{s}.csv"
                assert read(src)==[t for t in scores if t["scene"]==s]
                assert [r for (name,a),r in changes.items()if name==s]==read(d/f"{STAGE}_edits_{s}.csv")
                if mode=="direct":
                    assert [q for (name,a),q in fixed.items()if name==s]==[dict(mode=mode,**r)for r in read(d/f"assay_{STAGE}_direct_{s}.csv")]
            if mode=="direct":
                for name in ("rgbd","strict","left","right"):
                    assert all(items[s,name][k]==derived[s,name][k]for k in ("sse","ok10","ok2","miss","close","obj3_hit"))
            else:
                for name in ("rgbd","strict"):
                    assert fields[s,name]["field"]==shadow[s,name+"_288"]["field"]
            for a in ARMS:
                r=items[s,a]
                before=items[s,"compact"if mode=="direct"else "protected"]
                assert int(r["net"])==int(r["gained"])-int(r["harmed"])==int(r["ok10"])-int(before["ok10"])
                assert all(r[k]==before[k]for k in ("views","obj3_n","obj7_n","valid"))
                if a in ARMS[:6]:
                    continue
                weight=changes[s,a]
                assert int(fields[s,a]["points"])==2*n
                assert weight["model"]==(ref if a.split("_")[0]in ("learned","checked")else "none")
                assert 0<=int(weight["actual"])<=2*n and 0<=int(weight["chosen"])<=n
            share=lambda name:int(changes[s,name+"_thick"]["chosen"])
            assert share("open")>=share("twice") and share("broad")>=share("local")==share("shuffled")
            for a in TINT:
                assert all(items[s,a+"_tint"][k]==items[s,a+"_thick"][k]for k in ("ok2","ok10","miss","close","obj3_hit","obj7_hit"))
        for a in ARMS:
            def avg(k):
                return round(mean(float(items[s,a][k])for s in scenes),5)
            narrow=[]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in scenes)==n
                narrow=[sum(int(fixed[s,a][k])for s in scenes)for k in ("r3_shape","r7_shape","r3_center")]
            print(mode,a,*[sum(int(items[s,a][k])for s in scenes)for k in ("obj3_hit","obj7_hit")],
                 *narrow,*[avg(k)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    cli.add_argument("--maps",action="store_true")
    args=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    d=root/"results"if root else PUBLIC
    basis(d,root)
    if args.maps:
        actual(d,root)
