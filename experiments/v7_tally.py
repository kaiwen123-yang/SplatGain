"""Audit the geometry-locked RGB updates, process profiles and cold blocks."""
import argparse
from statistics import median,mean
from pathlib import Path
import json
import os
from experiments.v7_results import (read,sha,TUM,ETH,SCAN,COR,PANEL,PUBLIC,OLD,verify_group,METRICS,maps,subset)
from experiments.v7_compare import assay,SCENES

COLORS="same near mix sensor robust joint prior insert shaded newonly sparse bounded".split()


def color_checks(d,root):
    maps(d,root,"colors",COLORS)
    for m in ("direct","prior"):
        inp={(t["scene"],t["arm"]):t for t in read(d/("layered_"+m+".csv"))}
        for t in read(d/("colors_"+m+".csv")):
            s=t["scene"]
            base=inp[s,"compact" if t["arm"]=="compact" else "joint_11"]
            for key in ("valid","ok10","ok2","miss","close","distant","edge10","gained","harmed","obj3_hit","obj7_hit"):
                assert int(t[key])==int(base[key])
            if root and t["arm"]!="compact":
                import numpy as np
                from splatgain.v5_wire import decode
                prior=root/"layered"/m/"maps"/s/"joint_11.sgx"
                new=root/"colors"/m/"maps"/s/(t["arm"]+".sgx")
                assert np.array_equal(decode(prior.read_bytes())[:,:11],decode(new.read_bytes())[:,:11])
    subset(d,root,"depthfit",SCENES+("1_desk","1_room","cables_1","lap3"),("direct",),17)
    assay(d,"depthfit",root)


def readout(tables):
    for s in TUM:
        for k in ("queries","valid","views"):
            assert len({t[k]for t in tables if t["scene"]==s})==1
    b={(t["scene"],t["arm"]):t for t in tables}
    assert len(b)==len(tables)==36
    for t in tables:
        assert float(t["ok10_pct"])+float(t["close_pct"])+float(t["distant_pct"])+float(t["miss_pct"])<100.000001
        assert abs(sum(float(t[k+"_pct"])for k in ("ok10","close","distant","miss"))-100.)<1.e-6
    return b


def warm(d,root):
    if root:
        verify_group(root,"resident",5)
    profiles=read(d/"profile.csv")
    series=read(d/"resident.csv")
    results=read(d/"speed.csv")
    assert len(series)==32 and len(profiles)==4
    by=readout(results)
    ref={(r["scene"],r["arm"]):r for r in read(d/"layered_direct.csv")}
    for t in profiles:
        s=t["scene"]
        q=by[s,"serial"]
        assert t["field"]==q["field"]
        assert abs(float(ref[s,"joint_11"]["ok10_pct"])-float(q["ok10_pct"]))<.02
        if root:
            assert sha(root/"profile"/s/"field.sgx")==t["field"]
    for t in series:
        s=t["scene"]
        a=t["arm"]+"_"+t["rep"]
        q=by[s,a]
        assert q["field"]==t["map_id"] and t["size"]==q["size"]
        assert abs(sum(float(t[k+"_s"])for k in ("track","initial","network","finish"))-float(t["process_s"]))<1.e-6
        if root:
            assert sha(root/"speed"/t["arm"]/t["rep"]/s/"field.sgx")==q["field"]
            assert sha(root/"speed/views"/s/(a+".csv"))==q["table"]
    print("profile",sum(float(q["seconds"])for q in profiles))
    for a in ("links","light"):
        group=[q for q in series if q["arm"]==a]
        for j in range(4):
            assert sum(int(q["writes"])for q in group if int(q["rep"])==j)==418
            assert sum(int(by[s,a+"_"+str(j)]["views"])for s in TUM)==81
        warm=sum(median(float(t["process_s"])for t in group if t["scene"]==s and t["rep"]!="0")for s in TUM)
        print(a,warm,max(float(t["peak_mib"])for t in group),sum(int(t["concurrent"])for t in group),
              [round(mean(float(q[k])for q in results if q["arm"].startswith(a)),6)for k in METRICS])


def cold(d,root,group="cycle"):
    name="cold" if group=="cycle" else group
    if root:
        verify_group(root,group,5)
    logs=read(d/(name+"_batch.csv"))
    rows=read(d/(name+"_maps.csv"))
    by=readout(rows)
    assert len(logs)==36
    for s in TUM:
        for k in ("sensor","camera","writes"):
            assert len({q[k]for q in logs if q["scene"]==s})==1
    for q in logs:
        s,a,j=q["scene"],q["arm"],q["rep"]
        t=by[s,a+"_"+j]
        assert q["map_id"]==t["field"] and q["size"]==t["size"]
        if root:
            from experiments.v7_cycle import artifact
            assert sha(artifact(root/group/j/a/s,a))==q["map_id"]
            assert sha(root/group/"views"/s/(a+"_"+j+".csv"))==t["table"]
            assert q["map_id"]==next(t["map_id"]for t in json.loads((root/group/j/a/"checked.json").read_text())if t["scene"]==s)
    for a in (("go","protected","links") if group in ("complete","isolated") else ("go","links","light")):
        durations=[]
        for j in range(3):
            batch=[t for t in logs if (t["arm"],int(t["rep"]))==(a,j)]
            assert [q["scene"]for q in batch]==list(TUM[j:]+TUM[:j])
            assert sum(int(q["writes"])for q in batch)==418
            assert sum(int(by[s,a+"_"+str(j)]["views"])for s in TUM)==81
            assert len({q["batch_s"]for q in batch})==1
            assert len({q["other"]for q in batch})==1
            total=float(batch[0]["batch_s"])
            assert total>=sum(float(q["map_s"])for q in batch)
            durations.append(total)
            print(a,j,round(total,5),round(sum(float(q["inner_s"])for q in batch),5),batch[0]["peak_mib"],batch[0]["other"])
        print(a,median(durations),[round(mean(float(t[k])for t in rows if t["arm"].startswith(a+"_")),6)for k in METRICS])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("warm","cold","color","sprint"),default="warm")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    if opt.part=="sprint":
        cold(root/"results" if root else PUBLIC,root,"sprint")
    else:
        {"warm":warm,"cold":cold,"color":color_checks}[opt.part](root/"results" if root else PUBLIC,root)
