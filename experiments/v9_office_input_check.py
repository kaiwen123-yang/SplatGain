"""Review the disjoint synthetic office input inventory without opening any query image."""
from math import isfinite
import re
from experiments.v9_check import HERE,table,index

IDS=tuple("0123")
SENSORS=("clean","noise")
WIDTHS=("160","640")
CALIBRATION=("published","previous","next","unflipped","inverse","stationary")
LENGTHS=(1508,965,880,1240)


def verify():
    meta=index(table(HERE/"office_source.csv"),"task")
    assert len(meta)==12 and len({x["sha256"]for x in meta.values()})==12
    assert all(re.fullmatch("[a-f0-9]{64}",x["sha256"]) for x in meta.values())
    assert sum(int(x["bytes"])for x in meta.values())==4160502285
    assert sum(int(x["files"])for x in meta.values())==1958
    data=index(table(HERE/"office_writes.csv"),"path sensor width",[IDS,SENSORS,WIDTHS])
    probes=index(table(HERE/"office_calibration.csv"),"path variant",[IDS,CALIBRATION])
    for j,n in zip(IDS,LENGTHS,strict=True):
        shots=range(2 if j=="0"else 1,n+1)
        keys={i for i in shots if i%8==1}
        tests={i for i in shots if i%40==5}
        assert not keys&tests
        assert int(meta["pose"+j,]["entries"])==len(shots)
        for name in SENSORS:
            x=meta[name+j,]
            assert int(x["first"])==int(j=="0") and int(x["last"])==n
            assert int(x["writes"])==len(keys) and int(x["queries"])==(len(tests)if name=="clean"else 0)
            assert int(x["files"])==(2*(len(tests)+len(keys))if name=="clean"else len(keys))
            for w in WIDTHS:
                r=data[j,name,w]
                assert r["rgb"]==data[j,"clean",w]["rgb"] and int(r["count"])==len(keys)
                assert 0<int(r["valid"])<=int(r["total"])==int(w)**2*3*len(keys)//4
                assert re.fullmatch("[a-f0-9]{64}",r["stream"])
        for key in CALIBRATION:
            x=probes[j,key]
            assert all(isfinite(float(v))for k,v in x.items()if k!="variant")
            assert 0<int(x["ok2"])<=int(x["ok10"])<=int(x["visible"])<=int(x["points"])
            assert abs(float(x["hit2_pct"])-100*int(x["ok2"])/int(x["visible"]))<1.e-8
            assert abs(float(x["all2_pct"])-100*int(x["ok2"])/int(x["points"]))<1.e-8
            if key!="published":
                primary=probes[j,"published"]
                assert all(float(x[k])<float(primary[k]) for k in ("all2_pct","hit2_pct"))
                assert float(x["cap_mm"])>float(primary["cap_mm"])
    assert len({x["stream"]for x in data.values()})==16
    print("office sources",len(meta),"streams",len(data),"writing comparisons",len(probes))
    print("writes",sum(int(meta["clean"+j,]["writes"])for j in IDS),"sealed",sum(int(meta["clean"+j,]["queries"])for j in IDS))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
