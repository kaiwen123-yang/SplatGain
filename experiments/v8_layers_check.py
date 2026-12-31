"""Validate each structural upper bound against every admissible single-layer selection."""
from itertools import product
import argparse
from statistics import mean
from experiments.v8_check import HERE,index,table
from experiments.v8_composite_check import LAPS,TUM,GROUPS,PRIMARY,WIDTHS
from experiments.v8_joint_check import output

RULES=("supplement","seed","near","far","opacity","blend")
READS=("expected","band_ray")
CASES=tuple(product(TUM+PRIMARY,WIDTHS))+tuple((s,"160")for s in LAPS)


def verify():
    bounds=index(table(HERE/"layers.csv"),"scene width reader")
    rows=index(table(HERE/"layer_policy.csv"),"scene width reader arm")
    raw=index(table(HERE/"real_grid_read.csv"),"scene width arm reader")
    synth=index(table(HERE/"grid_read.csv"),"scene width spacing arm reader")
    private=index(table(HERE/"unranged_read.csv"),"scene width arm")
    assert len(bounds)==78 and len(rows)==468
    for (s,w),k in product(CASES,READS):
        b=bounds[s,w,k]
        num=lambda t:int(b[t])
        v=rows[s,w,k,"supplement"]
        x=rows[s,w,k,"seed"]
        if s in TUM or s in PRIMARY:
            q=raw[s,w,"vector",k]if s in TUM else synth[s,w,"4","vector",k]
            assert all(v[t]==q[t]for t in ("views","valid","miss","ok10","ok2","close","r3_hit","r7_hit"))
        elif k=="expected":
            assert all(v[t]==private[s,w,"mix"][t]for t in ("views","valid","ok10","ok2"))
        assert 0<=num("edge_split")<=num("split")<=num("support")<=num("valid")
        for tol in ("2","10"):
            assert num("either"+tol)==sum(num(t+tol)for t in ("seed_only","new_only","common"))
            assert num("either"+tol)==int(v["ok"+tol])+num("recover"+tol)
            assert num("either"+tol)==int(x["ok"+tol])+num("forfeit"+tol)
            assert num("recover"+tol)<=num("seed_only"+tol) and num("forfeit"+tol)<=num("new_only"+tol)
        assert 0<=num("either2")<=num("either10")<=num("valid")
        for f in ("r3_","r7_"):
            assert num(f+"seed")+num(f+"supplement")==num(f+"either")+num(f+"both")
            assert 0<=num(f+"both")<=num(f+"either")<=num(f+"possible")<=num(f+"all3")<=num(f+"centre")<=num(f+"n")
        for a in RULES:
            u=rows[s,w,k,a]
            assert u["valid"]==b["valid"] and u["views"]==b["views"]
            assert int(u["valid"])==sum(int(u[t])for t in ("ok10","close","distant","miss"))
            assert int(u["ok10"])-int(v["ok10"])==int(u["gain"])-int(u["harm"])
            assert all(u[t]==v[t]for t in ("edge","r3_n","r7_n","views","miss","long_n"))
            if a!="blend":
                assert int(u["ok2"])<=num("either2") and int(u["ok10"])<=num("either10")
                assert all(int(u[t+"_hit"])<=num(t+"_possible")for t in ("r3","r7"))
    return bounds,rows


def aggregate(bounds,rows):
    for g,scenes in GROUPS.items():
        for w,k in product(("160",)if g=="corridor"else WIDTHS,READS):
            ref=[bounds[s,w,k]for s in scenes]
            pct=lambda q,t,v:mean(100.*int(y[t])/int(y[v])for y in q)
            d={t:pct(ref,t,"valid")for t in ("either10","either2","recover10","forfeit10","split")}
            for f in ("r3_","r7_"):
                for t in ("either","centre","all3","possible"):
                    d[f+t]=pct(ref,f+t,f+"n")
            for a in RULES:
                chosen=[rows[s,w,k,a]for s in scenes]
                yield dict(group=g,width=w,reader=k,arm=a,maps=len(scenes),views=sum(int(x["views"])for x in chosen),
                    **{t:pct(chosen,t,"valid")for t in ("ok10","ok2","close","miss","distant")},
                    edge=pct(chosen,"edge10","edge"),r3=pct(chosen,"r3_hit","r3_n"),r7=pct(chosen,"r7_hit","r7_n"),**d)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    result=verify()
    output("layer_summary",aggregate(*result),a.check)
