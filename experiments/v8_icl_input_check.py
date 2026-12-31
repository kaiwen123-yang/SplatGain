"""Verify the synthetic source counts and the controlled interventions using just the committed tables."""
from itertools import product
from math import isfinite
from experiments.v8_check import HERE,table,index

IDS=("0","1","2","3")
SENSORS=("clean","noise")
HISTORY=("intact","gap")
MOTION=("natural","offset")
CASES=tuple(product(IDS,SENSORS,HISTORY,MOTION))
LABELS=tuple("_".join(k) for k in CASES)
COUNT=(1508,965,880,1240)


def verify():
    source=table(HERE/"icl_source.csv")
    assert len(source)==len({r["file"]for r in source})==len({r["sha256"]for r in source})==17
    assert sum(int(r["bytes"])for r in source)==5053835100
    calibration=index(table(HERE/"icl_calibration.csv"),"trajectory mode",
                      [IDS,("native","previous","next","vertical","x_flip","z_flip","x_previous","x_next","x_vertical")])
    d=index(table(HERE/"icl_data.csv"),"trajectory sensor history condition",[IDS,SENSORS,HISTORY,MOTION])
    for j in IDS:
        n=COUNT[int(j)]
        w,q=len(range(1,n+1,8)),len(range(5,n+1,40))
        assert not set(range(1,n+1,8)).intersection(range(5,n+1,40))
        fixed=calibration[j,"x_flip"]
        assert int(fixed["ok2"])>.95*int(fixed["valid"])
        for (i,k),v in calibration.items():
            if i!=j:
                continue
            assert k=="x_flip"or int(v["ok2"])<int(fixed["ok2"])
            assert int(v["frames"])==7 and v["valid"]==fixed["valid"]
            assert 0<int(v["ok2"])<=int(v["ok10"])<=int(v["hits"])<=int(v["valid"])
            assert 0<float(v["median_mm"])<=float(v["p90_mm"])
            assert 0<=min(float(v["rotation_max"]),float(v["centre_max"]))
            assert max(float(v["rotation_max"]),float(v["centre_max"]))<.0001
        for mode in SENSORS:
            row,=[r for r in source if r["task"]==mode+j]
            assert int(row["images"])==n+1 and int(row["first"])==0 and int(row["last"])==n
            assert int(row["writes"])==w and int(row["queries"])==q
            for history,m in product(HISTORY,MOTION):
                r=d[j,mode,history,m]
                assert 0<int(r["active"])<=int(r["cameras"])==w//2 and int(r["writes"])==w
                assert all(isfinite(float(r[t]))and float(r[t])>=0 for t in
                           ("old","new","zone","available","removed"))
                assert r["zone"]==d[j,"clean","intact","natural"]["zone"]
                assert int(r["zone"])<int(r["available"])
                assert r["new"]==d[j,mode,"intact","natural"]["new"]
                assert r["old"]==d[j,mode,history,"natural"]["old"]
                assert r["removed"]==d[j,mode,history,"natural"]["removed"]
                if history=="intact":
                    assert int(r["removed"])==0
                else:
                    assert int(r["old"])<int(d[j,mode,"intact",m]["old"])
                    assert 0<int(r["removed"])<=int(r["zone"])
                    if mode=="clean":
                        assert r["removed"]==r["zone"]
    print("verified",len(source),"source files",len(calibration),"calibration checks",len(d),"input conditions")
    return d


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
