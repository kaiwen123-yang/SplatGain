"""Final paired controls. Derive all rates from archived counters; check run artifacts with --live."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean,median
from experiments.v6_audit import TUM,ETH,SCAN,COR,PANEL,PUBLIC,TRIALS,read,sha,recount,live,verify_group,METRICS

AGREE="safe once twice soft fill axis prioronly accepted check".split()
VARIANTS="aligned pooled outside average".split()
PAIR=[f"{a}_{i}"for i in TRIALS for a in VARIANTS]+"analytic nomove noreveal noinner".split()


def agree(d,root):
    if root:
        verify_group(root,"agree",76)
    for m in ("direct","prior"):
        stats=recount(d/(m+"_agree.csv"),["compact",*AGREE])
        sub="agree/"+m
        if root:
            live(root,sub,AGREE,stats)
        rows=read(d/(m+"_actions.csv"))
        meta={(r["scene"],r["arm"]):r for r in rows}
        assert len(meta)==len(rows)==144
        for s in PANEL:
            if s in COR and not root:
                continue
            fields={r["arm"]:r for r in json.loads((root/sub/"maps"/s/"sealed.json").read_text())} if root else {a:meta[s,a]for a in AGREE}
            if root and s not in COR:
                assert all(str(fields[a][k])==v for a in AGREE for k,v in meta[s,a].items())
            names=("safe","twice","soft","fill","axis")
            n,count,hit,near=[int(fields["safe"][k])for k in ("valid","seen","ok10","near")]
            allowed=[k for k in names if int(fields[k]["ok10"])>=hit and int(fields[k]["near"])<=near
                     and int(fields[k]["seen"])>=count-.0001*n]
            best=max(allowed,key=lambda k:4*int(fields[k]["ok10"])+int(fields[k]["ok2"]))
            assert best==fields["accepted"]["selected"]
            assert fields["accepted"]["field"]==fields[best]["field"]
            assert all(stats[s,best][k]==stats[s,"accepted"][k]for k in ("sse","ok10","miss","close","obj7_hit"))
        for a in AGREE:
            print(m,a,*[round(mean(float(stats[s,a]["ok10_pct"])for s in g),6)for g in (TUM,ETH,SCAN,COR)],
                  *[sum(int(stats[s,a][k])for s in SCAN)for k in ("obj3_hit","obj7_hit")],
                  *[int(stats[s,a]["net"])for s in COR])


def pair(d,root):
    if root:
        verify_group(root,"pair",76)
    curves=read(d/"profiles.csv")
    assert len(curves)==360
    for radius,n in ((3,1214),(7,5870)):
        for arm in ("reference","compact","safe","twice","combined"):
            c=[r for r in curves if int(r["radius"])==radius and r["arm"]==arm]
            assert [int(r["cm"]) for r in c]==list(range(-5,31))
            assert all(0<=int(r["correct"])<=int(r["band"])<=int(r["valid"])<=int(r["n"])==n for r in c)
            for k in ("separated","correct"):
                v=[int(r[k])for r in c]
                assert v==sorted(v,reverse=True)
            if arm=="reference":
                assert int(c[15]["correct"])==n
    models={(r["kind"],r["seed"]):r["weights"]for r in read(d/"training.csv")}
    for m in ("direct","prior"):
        sub="pair/"+m
        stats=recount(d/(m+"_pair.csv"),["compact",*PAIR])
        if root:
            live(root,sub,PAIR,stats)
        rows=read(d/(m+"_paired_fields.csv"))
        idx={(r["scene"],r["arm"]):r for r in rows}
        assert len(rows)==len(idx)==16*len(PAIR)
        old={(r["scene"],r["arm"]):r for r in read(d/(m+"_agree.csv"))}
        for s in PANEL:
            for a,b in (("compact","compact"),("aligned_11","twice"),("analytic","prioronly")):
                assert abs(float(stats[s,a]["ok10_pct"])-float(old[s,b]["ok10_pct"]))<.02
            if s in COR and root is None:
                continue
            records=json.loads((root/sub/"maps"/s/"sealed.json").read_text()) if root else [idx[s,k]for k in PAIR]
            assert len({str(t["profile"])for t in records})==1
            assert len({str(t["source"])for t in records})==1
            for t in records:
                a=t["arm"]
                if a!="analytic":
                    k,j=a.split("_") if "_" in a else ("aligned","11")
                    assert models[k,j]==t["model"]
                assert int(t["points"])==int(t["profile"])+int(t["intermediate"])
                assert int(t["bytes"])==72+20*int(t["points"])
                if root and s not in COR:
                    assert all(str(t[k])==v for k,v in idx[s,a].items())
        for a in ["compact",*VARIANTS,*PAIR[-4:]]:
            aa=[a+"_"+str(j)for j in TRIALS] if a in VARIANTS else [a]
            score=lambda g,k:mean(float(stats[s,p][k]) for p in aa for s in g)
            hits=lambda g,k:sum(int(stats[s,p][k]) for p in aa for s in g)/len(aa)
            print(m,a,*[round(score(g,"ok10_pct"),6)for g in (TUM,ETH,SCAN,COR)],
                  *[round(hits(SCAN,k),2)for k in ("obj3_hit","obj7_hit")],
                  *[round(hits(COR,k),2)for k in ("gained","harmed","net")],
                  *[round(score(COR,k),5)for k in ("close_pct","miss_pct","psnr","ssim","lpips")])


def timing(d,root):
    if root:
        verify_group(root,"latency",5)
    ref={(r["scene"],r["arm"]):r for r in read(d/"direct_pair.csv")}
    logs=read(d/"twice_time.csv")
    rows=read(d/"twice_quality.csv")
    data={(q["scene"],int(q["rep"])):q for q in logs}
    maps={(q["scene"],int(q["arm"])):q for q in rows}
    assert len(maps)==len(data)==len(rows)==len(logs)==16
    model,=[q["weights"] for q in read(d/"training.csv") if (q["kind"],q["seed"])==("aligned","11")]
    cold=read(d/"process.csv")
    for s in TUM:
        assert len({maps[s,j]["queries"]for j in range(4)})==1
        for j in range(4):
            t,v=data[s,j],maps[s,j]
            assert t["model"]==model and t["map_id"]==v["field"] and t["size"]==v["size"]
            assert all({t[k]}=={q[k] for q in cold if q["scene"]==s}for k in ("sensor","camera","writes"))
            assert abs(sum(float(t[k+"_s"])for k in ("track","init","proposal","support","finish"))-float(t["process_s"]))<1.e-7
            assert ref[s,"aligned_11"]["valid"]==v["valid"]
            assert abs(float(ref[s,"aligned_11"]["ok10_pct"])-float(v["ok10_pct"]))<.02
            if root:
                assert sha(root/"twice"/str(j)/s/"field.sgx")==t["map_id"]
                assert sha(root/"twice/views"/s/(str(j)+".csv"))==v["table"]
    for j in range(4):
        assert sum(int(maps[s,j]["views"])for s in TUM)==81
        print(j,*[round(sum(float(data[s,j][k+"_s"])for s in TUM),4)
                   for k in ("process","track","init","proposal","support","finish")])
    print("sum of medians",sum(median(float(data[s,j]["process_s"])for j in (1,2,3)) for s in TUM),
          "other GPU clients at boundaries",sum(int(q["other_at_boundary"])for q in logs),
          "peak torch MiB",max(int(q["torch_peak_bytes"])for q in logs)/2**20)
    print("means",*[round(mean(float(v[k])for v in rows),6)for k in METRICS])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--part",choices=["agree","pair","timing"],default="agree")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"]) if opt.live else None
    {"agree":agree,"pair":pair,"timing":timing}[opt.part](root/"results"if root else PUBLIC,root)
