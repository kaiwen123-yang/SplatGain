"""Audit the whole learning trajectory, independently of final map selection."""
from math import isfinite
from statistics import mean
from experiments.v8_check import HERE,index,table
from experiments.v8_contrast_weights import KINDS,entries

SEEDS=("11","29","47")
EPOCHS=tuple(map(str,range(1,9)))


def verify():
    traces=index(table(HERE/"contrast_fit.csv"),"kind seed epoch",[KINDS,SEEDS,EPOCHS])
    registry=index(entries(),"kind seed",[KINDS,SEEDS])
    prev=table(HERE/"public_weights.csv")
    assert {r["sha256"] for r in prev}.isdisjoint({r["sha256"] for r in registry.values()})
    assert len({x["source"]for x in registry.values()})==27
    assert sum(int(q["bytes"])for q in registry.values())==4603755960
    for (k,n,e),row in traces.items():
        assert all(isfinite(float(v)) for key,v in row.items()if key!="kind")
        x=registry[k,n]
        assert row["params"]==x["params"]=="42620266"and x["arrays"]=="101"
        assert x["training"]=="a86dac0c85fc92c708ae1765b205a1deb44ac38e"
        assert row["train_samples"]=="488251" and row["diag_samples"]=="38349"
        assert int(row["step"])==int(e)*60 and float(row["grad"])>0.
        assert max(float(row["maximum"]),float(row["diag_maximum"]))<.001
        assert float(row["elapsed"])>(float(traces[k,n,str(int(e)-1)]["elapsed"])if int(e)>1 else 0.)
    for k in KINDS:
        print(k,*(round(mean(float(traces[k,n,"8"][name])for n in SEEDS),7)
                  for name in ("diag_geo","diag_event","diag_triplets")))
    print("verified",len(traces),"epochs",len(registry),"checkpoints",sum(int(x["step"])for x in registry.values()),"updates")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
