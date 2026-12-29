"""Cross-seed paired effects and checks for the independent camera witnesses."""
import argparse
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import (read,sha,TUM,ETH,SCAN,COR,TRIALS,PANEL,PUBLIC,OLD,verify_group,
                                     causes,verify_training,summarize,subset,maps)

MIX=("joint","pooled","outer","both")
FINAL=tuple(f"{k}_{i}"for i in TRIALS for k in MIX)+tuple(
    "fixed retain nobirth mute blank neutral flatpose wrongpose earlier geometry plain loose lift stiff raw".split())
JUNCTION="opacity credit base only fine soft full thin guard color drain flat fused free".split()
SCENES=("vista","vista_new","vista_b3","office")


def compare(d):
    for name in ("causes","anchor_causes"):
        observations=read(d/(name+".csv"))
        r={(x["scene"],x["variant"],x["arm"]):x for x in observations}
        def balanced(group,a,seeds):
            return summarize([r[s,"mix4",a+"_"+str(j)]for j in seeds for s in group])[0]*100
        for other in ("pooled","outer","both","shuffled"):
            g=PANEL[:16]
            effect=lambda group,js:balanced(group,"joint",js)-balanced(group,other,js)
            drops=[effect([s for s in g if s!=t],TRIALS)for t in g]
            each=[effect([s],TRIALS)for s in g]
            print(name,other,round(effect(g,TRIALS),4),[round(effect(g,[j]),4)for j in TRIALS],
                  "drop",round(min(drops),4),round(max(drops),4),"wins",sum(v>0 for v in each))


def assay(d,stage,root=None):
    rows=read(d/("assay_"+stage+".csv"))
    direct_only=("edge","optics","depthfit","boundary","side","reveal","interval","project","fastpatch")
    modes=("direct",) if stage in direct_only else ("direct","prior")
    if root:
        verify_group(root,"assay_"+stage,4*len(modes))
    expected=read(OLD/"visibility.csv")
    for m in modes:
        fields=read(d/(stage+"_"+m+".csv"))
        by={(r["scene"],r["arm"]):r for r in rows if r["mode"]==m}
        names={r["arm"]for r in fields}|{f"v6_aligned_{j}" for j in TRIALS}
        assert len(by)==len(names)*len(SCENES)
        for s in SCENES:
            for a in names:
                q=by[s,a]
                for r in ("3","7"):
                    n=sum(int(t["together3"]) for t in expected if (t["arm"],t["scene"],t["radius"])==("base",s,r))
                    assert n==int(q[f"r{r}_n"])
                    assert 0<=int(q[f"r{r}_shape"])<=int(q[f"r{r}_depth"])<=min(int(q[f"r{r}_center"]),int(q[f"r{r}_sides"]))<=n
                for t in ("ring","object"):
                    assert q[t+"_n"]==by[s,"compact"][t+"_n"]
                    assert sum(int(q[t+"_"+k])for k in ("ok","close","missing"))<=int(q[t+"_n"])
            if root:
                file=d/f"assay_{stage}_{m}_{s}.csv"
                assert all(dict(mode=m,**t)==by[s,t["arm"]]for t in read(file))
        for a in sorted(names):
            print(m,a,*[sum(int(by[s,a][k])for s in SCENES)for k in
                 ("r3_shape","r7_shape","r3_center","r3_sides","object_ok","ring_close")])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",choices=["anchor","junction","layered"],default="anchor")
    parser.add_argument("--live",action="store_true")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    if opt.part=="anchor":
        a=verify_training(d,root,True)
        b=read(d/"training.csv")
        assert all(a[q["kind"],q["seed"]]["schedule"]==q["schedule"] for q in b)
        causes(d,root,True)
        compare(d)
    elif opt.part=="junction":
        maps(d,root,"junction",JUNCTION)
        assay(d,"junction",root)
        assay(d,"edge",root)
        subset(d,root,"optics",SCENES+("1_desk","cables_1","lap3"),("direct",),17)
        assay(d,"optics",root)
    else:
        maps(d,root,"layered",list(FINAL))
        assay(d,"layered",root)
