"""Check clocks and two independent starting maps without accessing restricted source data."""
from statistics import median,mean
import argparse
from experiments.v5_audit import *


def verify_group(root,name,total):
    book=root/"receipts"
    group=json.loads((book/(name+".json")).read_text())
    assert len(group["done"])==total and not group["failed"]
    for n,h in group["done"].items():
        p=book/(name+"_"+n+".json")
        assert sha(p)==h
        item=json.loads(p.read_text())
        assert item["exit"]==0 and sha(root/"log"/item["log"])==item["log_sha"]
        assert all(sha(root/p)==v for p,v in item["outputs"].items())


def clock_check(d,root=None,version="v5"):
    if root:
        if (root/"receipts/reread.json").exists():
            verify_group(root,"reread",4)
            earlier=json.loads((root/"receipts/clock_measure.json").read_text())
            assert earlier["exit"]==0 and earlier["outputs"]["results/process.csv"]==sha(d/"process.csv")
        else:
            verify_group(root,"clock",5)
    logs=read(d/"process.csv")
    rows=read(d/"actual.csv")
    key=lambda r:(r["scene"],r["arm"],int(r["rep"]))
    clocks={key(r):r for r in logs}
    scores={key(r):r for r in rows}
    assert set(scores)==set(clocks) and len(scores)==len(rows)==len(logs)==24
    assert sorted(int(r["order"])for r in logs)==list(range(24))
    for s in TUM:
        for k in ("sensor","camera","writes"):
            assert len({q[k] for q in logs if q["scene"]==s})==1
        for k in ("queries","valid","views"):
            assert len({q[k] for q in rows if q["scene"]==s})==1
    for k,q in scores.items():
        r=clocks[k]
        assert q["field"]==r["map_id"] and q["size"]==r["output_bytes"]
        if root:
            s,a,j=k
            path=root/"process/raw"/("r"+str(j))/s/a
            f=path/"field.sgx" if a==version else next((path/"goRun/gs/merged").glob("*/point_cloud.ply"))
            assert sha(f)==q["field"]
            p=root/"process/views"/s/(a+"_"+str(j)+".csv")
            assert sha(p)==q["table"]
            v=read(p)
            assert sum(int(x["valid"])for x in v)==int(q["valid"])
            for field in ("ok2","ok10","close","miss","distant"):
                assert abs(100*sum(int(x[field])for x in v)/int(q["valid"])-float(q[field+"_pct"]))<1.e-7
    for arm in ("go",version):
        b=[r for r in logs if r["arm"]==arm]
        t=[r for r in rows if r["arm"]==arm]
        assert sum(int(q["writes"])for q in b)==1254 and sum(int(q["views"])for q in t)==243
        duration=sum(median(float(q["process_s"])for q in b if q["scene"]==s)for s in TUM)
        print(arm,round(duration,5),max(float(q["peak_mib"])for q in b),sum(int(q["concurrent"])for q in b),
            [round(mean(float(q[k])for q in t),6) for k in METRICS],
            [round(sum(float(q["process_s"])for q in b if q["rep"]==str(j)),4)for j in range(3)])


def reconcile(root):
    verify_group(root,"counter",76)
    for method in ("direct","prior"):
        d=root/method
        maps=[]
        rows=[]
        for s in PANEL:
            items=json.loads((d/"maps"/s/"sealed.json").read_text())
            for q in items:
                f=d/"maps"/s/(q["arm"]+".sgx")
                assert sha(f)==q["field"] and f.stat().st_size==q["size"]==20*q["points"]+72
                assert sha(d/"inputs"/s/"seed.sg16")==q["source"]
                if s not in COR:
                    maps.append(q)
            rows.extend(read(d/"results"/("panel_"+s+".csv")))
        table(d/"results","scores",rows)
        table(d/"results","maps",maps)
        check(d/"results",method)


def check(d,mode):
    r=read(d/"scores.csv")
    m=read(d/"maps.csv")
    assert len(m)==len({(q["scene"],q["arm"])for q in m})==240
    assert all(q["scene"] in PANEL[:16] for q in m)
    p={(q["scene"],q["arm"]):q for q in r}
    assert len(p)==len(r)==304 and sum(int(q["views"]) for q in r)==26096
    for s in PANEL:
        base=p[s,"compact"]
        for row in [q for q in r if q["scene"]==s]:
            assert all(row[k]==base[k]for k in ("views","lost","valid","edge","obj3_n","obj7_n","r3_n","r7_n"))
            assert int(row["net"])==int(row["ok10"])-int(base["ok10"])==int(row["gained"])-int(row["harmed"])
            assert sum(int(row[k])for k in ("ok10","close","miss","distant"))==int(row["valid"])
            for key in ("ok2","ok10","edge10","miss","close"):
                den=int(row["edge" if key=="edge10"else "valid"])
                assert abs(100*int(row[key])/den-float(row[key+"_pct"]))<1.e-8
            assert abs(10*math.log10(65025*int(row["channels"])/int(row["sse"]))-float(row["psnr"]))<1.e-8
            assert abs(100*float(row["abs_m"])/int(row["hits"])-float(row["mae_cm"]))<1.e-8
    for group in (TUM,ETH,SCAN,COR):
        print(mode,group[0])
        for a in ("compact","credit","plain","pool","credit_11","unfiltered_11","own_11","offset_11","retain_11","fixed_11","mute_11"):
            arms=[f"{a}_{j}"for j in TRIALS] if a in ("credit","plain","pool")else [a]
            data=[p[s,x]for s in group for x in arms]
            print(a,*[round(mean(float(v[k])for v in data),5) for k in METRICS],
                  *[round(sum(int(v[k])for v in data)/len(arms),2)for k in ("r3_hit","r7_hit","obj3_hit","obj7_hit","net")])
        for other in ("plain","pool"):
            delta=[[float(p[s,f"credit_{j}"]["ok10_pct"])-float(p[s,f"{other}_{j}"]["ok10_pct"])for j in TRIALS]for s in group]
            by=list(map(mean,delta))
            print(other,"win",sum(x>0 for x in by),"seeds",*[round(mean(l),5)for l in zip(*delta)],
                  "omission",round(min(mean(by[:i]+by[i+1:])for i in range(len(group))),5))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--clock",action="store_true")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"]) if opt.collect else None
    if opt.clock:
        clock_check(root/"results" if root else PUBLIC,root)
    elif root:
        reconcile(root)
    else:
        for name in ("direct","prior"):
            check(PUBLIC/name,name)
