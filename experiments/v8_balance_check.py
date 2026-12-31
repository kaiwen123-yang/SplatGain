"""Keep the numerical repair contrast separate from nondeterministic field regeneration."""
from itertools import product
from math import isfinite
from experiments.v8_check import HERE,index,table


def verify():
    lookup={}
    scores={}
    for group,sheet in (("synthetic","icl_dense"),("corridor","reflow")):
        graded={(v["scene"],v.get("condition","given"),v["arm"]):v for v in table(
            HERE/("icl_score.csv" if group=="synthetic"else"reflow_score.csv"))if v.get("family","dense")=="dense"}
        for r in table(HERE/(sheet+".csv")):
            if float(r["max_error"])>.001:
                key=group,r["scene"],r.get("condition","given"),r["arm"]
                lookup[key]=float(r["max_error"])
                scores[key]=graded[key[1:]]
    meta=index(table(HERE/"balance.csv"),"study scene condition arm")
    rows=index(table(HERE/"balance_score.csv"),"study scene condition arm phase")
    phases=("registered","repeat","balanced")
    assert len(meta)==50 and set(meta)==set(lookup)
    assert len(rows)==150 and set(rows)=={(*k,p)for k,p in product(meta,phases)}
    for k,r in meta.items():
        assert float(r["initial"])==lookup[k]
        assert all(isfinite(float(v)) and float(v)>=0. for key,v in r.items() if key not in ("study","scene","condition","arm"))
        assert 0<=int(r["doubled"])<=int(r["retested"])<=int(r["observed"])
        assert (float(r["before"])>.001)==(int(r["original_over"])>0)
        assert (float(r["after"])>.001)==(int(r["remaining"])>0)
        prev=scores[k]
        for step in phases:
            v=rows[*k,step]
            assert v["valid"]==prev["valid"] and v["views"]==prev["views"]
            assert int(v["ok10"])-int(prev["ok10"])==int(v["fixed"])-int(v["broken"])
            assert int(v["valid"])==sum(int(v[z]) for z in ("ok10","miss","distant","close"))
            if step=="registered":
                assert all(v[j]==prev[j]for j in ("ok10","ok2","miss","close","distant","sse"))
            prev=v
    for group in ("synthetic","corridor"):
        keys=[k for k in meta if k[0]==group]
        assert len(keys)==(17 if group=="synthetic"else 33)
        assert not sum(int(meta[k]["remaining"])for k in keys)
        print(group,len(keys),"maps","max residual",max(float(meta[k]["after"]) for k in keys))
        for p in phases[1:]:
            print(p,*(sum(int(rows[*k,p][v])for k in keys)for v in ("valid","fixed","broken")))
    return meta,rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
