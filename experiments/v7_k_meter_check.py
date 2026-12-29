"""Validate raw-frame identities and timing boundaries before deriving any K throughput."""
import os
from pathlib import Path
import json
import argparse
from statistics import mean,median
from experiments.v7_results import PUBLIC,read,sha,verify_group,TUM

RAW=("joint6","joint4","pooled6","outer6","both6","retained6")
METRICS=("ok10_pct","ok2_pct","miss_pct","close_pct","psnr","ssim","lpips")


def evidence(d):
    controls={q["scene"]:q for q in read(d/"stream_serial.csv")}
    samples={q["scene"]:q for q in read(d/"stream_maps.csv")if q["arm"]=="serial"}
    assert set(controls)==set(samples)==set(TUM)
    return controls,samples


def match(t,v,x,y):
    assert all(t[k]==x[k]for k in ("sensor","camera","writes","registration"))
    assert all(v[k]==y[k]for k in ("views","queries","valid"))
    assert t["scene"]==v["scene"]


def raw(d,root):
    control,samples=evidence(d)
    runs=read(d/"k_system.csv")
    scores=read(d/"k_system_scores.csv")
    weights={t["kind"]:t["file"]for t in read(d/"k_native_export_11.csv")}
    index={(q["scene"],q["arm"]):q for q in scores}
    assert len(runs)==24 and len(scores)==len(index)==48
    assert [(q["arm"],q["scene"])for q in runs]==[(a,s)for a in RAW for s in TUM]
    if root:
        from experiments.v7_k_stream import verify,STORE
        verify_group(root,"k_system",28)
        assert scores==[r for s in TUM for r in read(d/f"k_system_scores_{s}.csv")]
    for t in runs:
        s,a=t["scene"],t["arm"]
        v=index[s,a]
        old=index[s,a+"_before"]
        assert t["map_id"]==v["field"]and t["initial"]==old["field"]
        assert t["n"]==old["points"]and t["final"]==v["points"]
        assert int(t["n"])+int(t["born"])==int(t["final"])
        assert int(t["reduced"])+int(t["increased"])<=int(t["n"])
        assert t["model"]==weights[a[:-1]]and t["steps"]==a[-1]
        assert t["views"]==t["writes"]and t["seed"]=="11"and t["threads"]=="20"
        assert t["map_id"]!=t["initial"]
        match(t,v,control[s],samples[s])
        match(t,old,control[s],samples[s])
        assert all(float(t[k])>0 for k in ("load_s","initial_s","update_s","runtime_s","all_s"))
        if root:
            assert t=={k:str(v)for k,v in verify(s,a,STORE/a/s).items()}
    for a in RAW:
        r=[q for q in runs if q["arm"]==a]
        assert sum(int(t["writes"])for t in r)==418
        assert sum(int(index[s,a]["views"])for s in TUM)==81
        for tag in (a+"_before",a):
            print(tag,*[round(mean(float(index[s,tag][k])for s in TUM),6)for k in METRICS])
        print("actual edits",*[sum(int(q[k])for q in r)for k in ("reduced","increased","born")])


def cold(d,root):
    control,samples=evidence(d)
    expected=[]
    tags=("go","joint6","joint4")
    for j in range(3):
        for i in range(4):
            s=TUM[(j+i)%4]
            k=(j+i)%3
            expected.extend((s,a,j)for a in tags[k:]+tags[:k])
    runs=read(d/"k_cold.csv")
    scores=read(d/"k_cold_scores.csv")
    assert len(runs)==len(scores)==36
    assert expected==[(r["scene"],r["arm"],int(r["rep"]))for r in runs]
    index={(q["scene"],q["arm"]):q for q in scores}
    assert len(index)==36
    if root:
        from experiments.v7_k_meter import output,HOME
        verify_group(root,"k_cold",5)
        assert scores==[r for s in TUM for r in read(d/f"k_cold_score_{s}.csv")]
    clock={}
    for i,r in enumerate(runs):
        a,j,s=r["arm"],int(r["rep"]),r["scene"]
        assert int(r["sequence"])==i and r["width"]=="160"
        assert int(r["samples"])>0 and float(r["peak_mib"])>0.
        assert 0.<float(r["tracker_s"])<=float(r["finish_s"])<=float(r["process_s"])
        q=index[s,f"{a}_{j}"]
        assert q["field"]==r["field"]and q["points"]==r["points"]and q["size"]==r["bytes"]
        match(r,q,control[s],samples[s])
        clock[a,j,s]=r
        if root:
            assert sha(output(j,s,a))==q["field"]
            proof=json.loads((HOME/str(j)/a/(s+".json")).read_text())
            assert {k:str(v)for k,v in proof.items()}==r
    elapsed={}
    for a in tags:
        per=[median(float(clock[a,j,s]["process_s"])for j in range(3)) for s in TUM]
        elapsed[a]=sum(per)
        q=[r for r in runs if r["arm"]==a]
        good=[r for r in q if all(clock[v,int(r["rep"]),r["scene"]][k]=="0"for k in ("foreign","unknown")for v in ("go",a))]
        ratio=[float(clock["go",int(t["rep"]),t["scene"]]["process_s"])/float(t["process_s"])for t in good]
        print(a,"cold",round(elapsed[a],5),"speed",round(elapsed["go"]/elapsed[a],5),
              "uncontested",len(good),round(median(ratio),4)if ratio else "NA","peak",max(float(t["peak_mib"])for t in q))
        print(a,"quality",*[round(mean(float(index[s,f"{a}_{j}"][k])for s in TUM for j in range(3)),6)for k in METRICS])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--cold",action="store_true")
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    (cold if opt.cold else raw)(root/"results"if root else PUBLIC,root)
