"""Verify that every recorded violation was retried; preserve the tiny signed map changes."""
from experiments.v8_residual_check import HERE,table,index,LAPS,SEEDS,revisit


def verify():
    original=index(table(HERE/"residual_write.csv"),"scene arm")
    target={k for k,q in original.items()if int(q["over_limit"])>0}
    assert target and len(target)==40 and all(s in LAPS for s,_ in target)
    target.update((s,"odds_"+n)for s in LAPS for n in SEEDS)
    written=index(table(HERE/"stable_write.csv"),"scene arm")
    assert set(written)==target
    raw=index(table(HERE/"residual_score.csv"),"scene arm")
    rows=index(table(HERE/"stable_score.csv"),"scene arm")
    assert set(rows)==target|{(s,"stable_"+k)for s,k in target}|{(s,k)for s in LAPS for k in ("compact","separate")}
    for key,v in written.items():
        assert int(v["tried"])==2*int(v["groups"])
        assert v["input_over"]==original[key]["over_limit"] and v["input_error"]==original[key]["max_error"]
        assert int(v["over_limit"])==0 and 0.<=float(v["max_error"])<=.001
    for key,r in rows.items():
        s,k=key
        assert int(r["valid"])==sum(int(r[f])for f in ("ok10","close","distant","miss"))
        assert int(r["ok10"])-int(raw[s,"compact"]["ok10"])==int(r["gained"])-int(r["harmed"])
        if not k.startswith("stable_"):
            for field in ("views","valid","lost","ok2","ok10","miss","close","distant","sse","r3_hit","r7_hit"):
                assert r[field]==raw[key][field]
    total=lambda col:sum(int(q[col])for q in written.values())
    assert total("input_over")==total("retried")==48
    print("maps",len(target),"groups",total("tried"),"retried",total("retried"),"remaining",total("over_limit"))
    for k in ("ok10","ok2","miss","close","distant"):
        changes=[int(rows[s,"stable_"+a][k])-int(rows[s,a][k])for s,a in target]
        print(k,"min max equal",min(changes),max(changes),changes.count(0))
    for n in SEEDS:
        print(n,*(revisit(rows,arm+n)["ok10_pct"]for arm in ("odds_","stable_odds_")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
