"""Read all closed secondary measurements alongside their registered primary maps."""
from pathlib import Path
from statistics import mean
from experiments.v3bw_panel import (PANEL,title,LOCAL,PUB,LOG,ROOT,input_set,read,publish,digest,
                                    WEIGHTS,GEOMETRY,SEEDS,NAMES)
from experiments.v3bi_run import KEYS,LOWER


def metric_name(a):
    return [a+"_"+str(k) for k in SEEDS] if a in WEIGHTS else [a]


def aggregate():
    main=read(input_set.PUB/"scores.csv")
    known={(q["scene"],q["mode"],q["arm"]):q for q in main}
    rows=[]
    for s,m in PANEL:
        if title(s,m,"missing").exists():
            assert int(read(title(s,m,"missing"))[0]["writes"])<7
            continue
        block=read(title(s,m,"scores"))
        assert tuple(q["arm"] for q in block)==NAMES
        for q in block:
            a=q["arm"]
            assert digest(LOCAL/m/"scores"/s/a/"views.csv")==q["table"]
            assert all(q[k]==known[s,m,"au4"][k] for k in
               ("track","queries","valid","sensor","writes","planned","planned_views","missing_ref","views"))
            if a in GEOMETRY:
                assert q["origin"]==known[s,m,"au4"]["model"]
                assert q["bytes"]==known[s,m,"au4"]["bytes"]
                if not int(q["slots"]):
                    assert q["model"]==q["origin"]
        rows+=block
    data={(q["scene"],q["mode"],q["arm"]):q for q in rows}
    assert len(rows)==len(data)==len(read(PUB/"models.csv"))
    summaries,pairs=[],[]
    for m in ("known","sensor"):
        scenes=[s for s in input_set.LOCK if (s,m,"joint_11") in data]
        for s in scenes:
            data[s,m,"au4"]=known[s,m,"au4"]
        for name in (*WEIGHTS,"au4",*GEOMETRY):
            subset=[data[s,m,k] for k in metric_name(name) for s in scenes]
            if not subset:
                continue
            stat=dict(mode=m,arm=name,scenes=len(scenes),fields=len(subset),views=sum(int(q["views"]) for q in subset))
            for k in (*KEYS,"bytes"):
                numbers=[float(r[k]) for r in subset if r[k]!=""]
                stat[k]=mean(numbers) if numbers else ""
                stat[k+"_n"]=len(numbers)
            summaries.append(stat)
        cases=[("joint","common"),("joint","origin"),("relative","origin"),("relative","joint")]
        cases.extend(("relative",k) for k in WEIGHTS[4:])
        cases.extend((name,"au4") for name in GEOMETRY)
        cases.extend(("line_paired",k) for k in ("round_complete","line_add","across_paired","round_paired"))
        for left,right in cases:
            for k in KEYS:
                values={}
                for s in scenes:
                    x=[]
                    for a,b in zip(metric_name(left),metric_name(right),strict=True):
                        r=data[s,m,a][k]
                        t=data[s,m,b][k]
                        if r!="" and t!="":
                            x.append(float(r)-float(t))
                    if len(x)==len(metric_name(left)):
                        values[s]=x
                if not values:
                    continue
                diff={s:mean(v) for s,v in values.items()}
                sign=-1 if k in LOWER else 1
                omitted=[mean(v for s,v in diff.items() if s!=candidate) for candidate in diff] if len(diff)>1 else []
                seeds=[mean(q) for q in zip(*values.values(),strict=True)]
                pairs.append(dict(mode=m,arm=left,control=right,metric=k,n=len(values),
                    delta=mean(diff.values()),wins=sum(sign*w>0 for w in diff.values()),
                    min_seed=min(seeds),max_seed=max(seeds),min_omit=min(omitted,default=""),
                    max_omit=max(omitted,default=""),**{s:diff.get(s,"") for s in input_set.LOCK}))
    publish(PUB,"scores",rows)
    publish(PUB,"summary",summaries)
    publish(PUB,"paired",pairs)
    print("verified",len(rows),sum(int(q["views"]) for q in rows),"readouts",flush=True)


if __name__=="__main__":
    assert __debug__
    aggregate()
