"""Reconcile packed writing data, registration, model identity and deployed maps across four recordings."""
import os
import argparse
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,TUM,read,verify_group

SETTINGS={
    "h_low":("H","joint",160,2,False,"graph",1),
    "g_low":("G","joint",160,2,False,"graph",1),
    "i_low":("I","joint",160,2,False,"graph",1),
    "i_pool":("I","pooled",160,2,False,"graph",1),
    "i_outer":("I","outer",160,2,False,"graph",1),
    "i_low_static":("I","joint",160,2,False,"static",1),
    "i_middle":("I","joint",320,2,False,"graph",1),
    "i_full":("I","joint",640,2,False,"graph",1),
    "i_eight":("I","joint",640,8,False,"graph",1),
    "i_scalar":("I","joint",640,8,False,"graph",0),
    "i_anchor":("I","joint",640,8,True,"graph",1),
    "i_anchor_pool":("I","pooled",640,8,True,"graph",1),
    "i_anchor_outer":("I","outer",640,8,True,"graph",1)}


def check(d,root):
    ref={q["scene"]:q for q in read(d/"stream_serial.csv")}
    score={q["scene"]:q for q in read(d/"stream_maps.csv") if q["arm"]=="serial"}
    raw=read(d/"deployed_fields.csv")
    records={(t["arm"],t["scene"]):t for t in raw}
    scored=read(d/"deployed_maps.csv")
    maps={(t["arm"],t["scene"]):t for t in scored}
    assert len(raw)==len(records)==len(scored)==len(maps)==52
    if root:
        from experiments.v7_live_panel import validate,STORE
        verify_group(root,"deploy_panel",17)
        assert scored==[q for s in TUM for q in read(d/("deploy_quality_"+s+".csv"))]
    for name,(family,kind,width,count,anchor,method,axis)in SETTINGS.items():
        table=[q for q in raw if q["arm"]==name]
        assert [q["scene"]for q in table]==list(TUM)and sum(int(q["writes"])for q in table)==418
        if root:
            actual=validate(name,STORE/name,TUM)
            assert table==[{k:str(v)for k,v in t.items()}for t in actual]
        p=d/({"G":"owner","H":"comp","I":"rest"}[family]+"_fit_models.csv")
        if p.exists():
            model,=[q for q in read(p)if q["kind"]==kind and q["seed"]=="11"]
            assert all(q["model"]==model["weights"]for q in table)
        for q in table:
            s=q["scene"]
            assert all(q[k]==ref[s][k]for k in ("registration","writes","scheduled","camera","sensor"))
            assert q["family"]==family and q["kind"]==kind and q["engine"]==method and int(q["directional"])==axis
            assert int(q["mapping_width"])==width and int(q["windows"])==count
            assert q["anchor"]==(read(d/"inference.csv")[0]["sha256"]if anchor else "none")
            cost=sum(float(q[k+"_s"])for k in ("start","form","observe","capture","network","write","encode"))
            assert abs(cost-float(q["total_s"]))<1.e-5 and cost<=float(q["map_s"])
            assert 0<=int(q["shrunk"])<=int(q["possible"])<=int(q["proposed"])
            line=maps[name,s]
            assert all(q[k]==line[k]for k in ("points","field"))and line["size"]==q["bytes"]
            assert all(line[k]==score[s][k]for k in ("views","queries","valid"))
        group=[maps[name,s]for s in TUM]
        print(name,int(sum(int(q["points"])for q in group)),
             *[round(mean(float(q[k])for q in group),5)for k in ("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")],
             round(float(table[-1]["internal_s"]),3))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
