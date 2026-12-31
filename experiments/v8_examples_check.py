"""Reconcile the two extreme and four typical public excerpts against the timed trial."""
from hashlib import sha256
import struct
from experiments.v8_check import HERE, index, table
from experiments.v8_cost_check import TUM


def rate(v):
    return (int(v["fixed"])-int(v["broken"]))/int(v["valid"])


def verify():
    rows = table(HERE/"public_views.csv")
    picks = table(HERE/"examples.csv")
    assert len(rows)==81 and len(picks)==6
    scores = index(table(HERE/"budget_score.csv"),"scene arm")
    lookup = index(rows,"scene position")
    assert set(r["scene"] for r in rows)==set(TUM)
    for s in TUM:
        views = [r for r in rows if r["scene"]==s]
        assert [int(r["position"])for r in views]==list(range(1,len(views)+1))
        for a in ("go","all"):
            for k,target in (("ok","ok10"),("near","close"),("far","distant"),("miss","miss"),("sse","sse")):
                assert sum(int(v[a+"_"+k]) for v in views)==int(scores[s,a+"_0"][target])
            for v in views:
                assert sum(int(v[a+"_"+k]) for k in ("ok","near","far","miss"))==int(v["valid"])
                assert int(v["all_ok"])-int(v["go_ok"])==int(v["fixed"])-int(v["broken"])
    for v in picks:
        key=v["label"]
        file=(HERE/"figures"/(key+".png")).read_bytes()
        assert file[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack_from(">II",file,16)==(970,485)
        assert sha256(file).hexdigest()==v["sha256"]
        origin=lookup[v["scene"],v["position"]]
        assert all(v[k]==z for k,z in origin.items())
        if key in ("gain","loss"):
            assert origin==(max if key=="gain" else min)(rows,key=rate)
        else:
            group=sorted([r for r in rows if r["scene"]==key],key=rate)
            assert origin==group[(len(group)-1)//2]
    print(len(rows), "views", sum(rate(v)>0 for v in rows),"gains",sum(rate(v)<0 for v in rows),"losses")
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    verify()
