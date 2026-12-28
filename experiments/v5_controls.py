"""Pair each trained control by seed before reducing to sequence-level contrasts."""
from experiments.v5_audit import *
from experiments.v5_summary import verify_group
from statistics import median


def warm(d,root=None,early=False):
    tag="prefetch" if early else "resident"
    if root:
        verify_group(root,tag,5)
    t=read(d/(tag+".csv"))
    q=read(d/("fast.csv" if early else "warm.csv"))
    a={(r["scene"],int(r["rep"])):r for r in t}
    b={(r["scene"],int(r["arm"])):r for r in q}
    assert len(a)==len(b)==len(t)==len(q)==16 and set(a)==set(b)
    for k,r in a.items():
        s,j=k
        v=b[k]
        assert r["map_id"]==v["field"] and r["size"]==v["size"]
        assert int(r["points"])*20+72==int(r["size"])
        if root:
            assert sha(root/tag/str(j)/s/"field.sgx")==v["field"]
            assert sha(root/tag/"views"/s/(str(j)+".csv"))==v["table"]
    for s in TUM:
        assert len({a[s,j]["sensor"] for j in range(4)})==1
        assert len({b[s,j]["queries"] for j in range(4)})==1
    for j in range(4):
        assert sum(int(a[s,j]["writes"])for s in TUM)==418
        assert sum(int(b[s,j]["views"])for s in TUM)==81
        print("round",j,*[round(sum(float(a[s,j][k]) for s in TUM),5)
                          for k in ("process_s","track_s","seed_s","update_s")],
              "quality",*[round(mean(float(b[s,j][m]) for s in TUM),5)for m in METRICS])
    print("warm sum",sum(median(float(a[s,j]["process_s"])for j in (1,2,3))for s in TUM),
          "co-tenants",sum(int(v["concurrent"])for v in t),"peak",max(float(v["peak_mib"])for v in t))


def ablation(d,reference,root=None):
    if root:
        verify_group(root,"ablate",49)
    original=read(reference/"scores.csv")
    new=read(d/"scores.csv")
    meta=read(d/"maps.csv")
    trained=read(d/"training.csv")
    assert len(new)==19*10 and len(meta)==16*9 and len(trained)==9
    assert len({q["weights"]for q in trained})==9
    assert len({(q["scene"],q["arm"])for q in new})==190
    assert all(int(q["parameters"])==42687064 and int(q["updates"])==216 for q in trained)
    index={(q["scene"],q["arm"]):q for q in original}
    for q in new:
        s=q["scene"]
        assert s in PANEL
        ref=index[s,"compact"]
        assert all(q[k]==ref[k] for k in ("valid","views","lost","edge","obj3_n","obj7_n","r3_n","r7_n"))
        assert int(q["net"])==int(q["ok10"])-int(ref["ok10"])==int(q["gained"])-int(q["harmed"])
        assert int(q["ok10"])+int(q["miss"])+int(q["close"])+int(q["distant"])==int(q["valid"])
        assert abs(100*int(q["ok10"])/int(q["valid"])-float(q["ok10_pct"]))<1.e-8
        if q["arm"]=="compact":
            assert q["sse"]==ref["sse"]
        else:
            assert (s,q["arm"]) not in index
            index[s,q["arm"]]=q
    for q in meta:
        assert q["scene"] not in COR
        kind,seed=q["arm"].split("_")
        receipt,=[m for m in trained if (m["kind"],m["seed"])==(kind,seed)]
        assert q["model"]==receipt["weights"] and int(q["bytes"])==20*int(q["points"])+72
    print("control readouts",sum(int(v["views"])for v in new))
    for group in (TUM,ETH,SCAN,COR):
        print(group[0])
        for m in ("ok10_pct","edge10_pct","miss_pct","close_pct","lpips"):
            def values(s,i,arm):
                return float(index[s,arm+"_"+str(i)][m])
            def effect(s,i,a,b):
                return values(s,i,a)-values(s,i,b)
            target=lambda s,i:effect(s,i,"joint","plain")
            pooled=lambda s,i:effect(s,i,"pool","poolplain")
            terms={"inner":target,"pooled":pooled,"interaction":lambda s,i:target(s,i)-pooled(s,i),
                   "location":lambda s,i:effect(s,i,"joint","misplaced"),
                   "pose":lambda s,i:effect(s,i,"joint","local")}
            for name,fun in terms.items():
                by=[mean(fun(s,i)for i in TRIALS)for s in group]
                if m=="ok10_pct":
                    print(name,round(mean(by),6),"seeds",*[round(mean(fun(s,i)for s in group),6)for i in TRIALS],
                          "wins",sum(v>0 for v in by),"worst",round(min(mean(by[:j]+by[j+1:]) for j in range(len(by))),6))
                elif name=="interaction":
                    print(m,name,round(mean(by),6))


def color(d,reference,root=None):
    if root:
        verify_group(root,"radiance",38)
    rows=read(d/"color.csv")
    assert len(rows)==len({(r["scene"],r["arm"])for r in rows})==95
    source={r["scene"]:r for r in read(reference/"scores.csv")if r["arm"]=="joint_11"}
    fields=("valid","hits","ok2","ok10","edge10","miss","close","distant",
            "r3_hit","r7_hit","obj3_hit","obj7_hit","gained","harmed","lost","net")
    for s in PANEL:
        block={r["arm"]:r for r in rows if r["scene"]==s}
        assert set(block)=={"baseline","sensor","anchor","blend","new_only"}
        assert block["baseline"]["sse"]==source[s]["sse"]
        for q in block.values():
            assert all(q[k]==source[s][k] for k in fields)
            assert abs(float(q["psnr"])-10*math.log10(65025*int(q["channels"])/int(q["sse"])))<1.e-8
        if root:
            import numpy as np
            from splatgain.v5_wire import TYPE
            path=root/"radiance/maps"/s
            frozen=None
            for row in json.loads((path/"sealed.json").read_text()):
                f=path/(row["arm"]+".sgx")
                assert sha(f)==row["field"]
                values=np.frombuffer(f.read_bytes()[40:-32],"u1").reshape(-1,TYPE.itemsize)[:,:17]
                if frozen is None:
                    frozen=values.copy()
                assert np.array_equal(values,frozen)
    for g in (TUM,ETH,SCAN,COR):
        for method in ("baseline","sensor","anchor","blend","new_only"):
            data=[q for q in rows if q["arm"]==method and q["scene"] in g]
            print(g[0],method,*[round(mean(float(t[k])for t in data),6)for k in ("psnr","ssim","lpips")])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--resident",action="store_true")
    p.add_argument("--prefetch",action="store_true")
    p.add_argument("--color",action="store_true")
    p.add_argument("--live",action="store_true")
    args=p.parse_args()
    rt=Path(os.environ["SG_RUN"]) if args.live else None
    if args.color:
        color(rt/"results" if rt else PUBLIC,rt/"competitive/results" if rt else PUBLIC/"second",rt)
    elif args.resident or args.prefetch:
        warm(rt/"results" if rt else PUBLIC,rt,args.prefetch)
    elif rt:
        ablation(rt/"ablate/results",rt/"competitive/results",rt)
    else:
        ablation(PUBLIC/"ablate",PUBLIC/"second")
