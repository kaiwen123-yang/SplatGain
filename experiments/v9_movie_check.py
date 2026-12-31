"""The office review is a derived visualization. Its scores must equal the first room read."""
from math import isclose
import re
from experiments.v9_check import HERE,index,table
from experiments.v9_office_input_check import IDS,SENSORS


def verify():
    frames=table(HERE/"movie_views.csv")
    order=table(HERE/"movie_order.csv")
    item,=table(HERE/"movie.csv")
    data=index(table(HERE/"office_read.csv"),"path sensor width arm reader")
    assert item["name"]=="SplatGain-v9-office-depth.mp4"and int(item["bytes"])>1000000
    assert re.fullmatch("[0-9a-f]{64}",item["sha256"])
    n,fps=int(item["frames"]),int(item["fps"])
    assert fps==12 and n==2324 and isclose(n/fps,float(item["seconds"]))
    assert len(frames)==232 and len(order)==239
    positions=index(frames,"path sensor position")
    expected=[("intro","","",0,96)]
    for j in IDS:
        expected.append(("path",j,"",0,48))
        for m in SENSORS:
            size=(38,25,22,31)[int(j)]
            subset=[positions[j,m,str(i)]for i in range(1,size+1)]
            expected.extend(("view",j,m,i,8)for i in range(1,size+1))
            for q in subset:
                assert q["valid"]==positions[j,"clean",q["position"]]["valid"]
                assert int(q["fixed"])-int(q["broken"])==int(q["mass_ok2"])-int(q["go_ok2"])
                for name in ("mass","go"):
                    assert sum(int(q[name+"_"+k])for k in ("ok2","near2","far2","miss"))==int(q["valid"])
            for name in ("mass","go"):
                original=data[j,m,"640",name,"band_ray"]
                for k in ("sse","ok2","ok10","miss"):
                    assert sum(int(q[name+"_"+k])for q in subset)==int(original[k])
    expected.extend((("summary","","",0,96),("credit","","",0,84)))
    start=0
    for q,(kind,j,m,i,t)in zip(order,expected,strict=True):
        assert (q["kind"],q["path"],q["sensor"],int(q["position"]))==(kind,j,m,i)
        assert int(q["first"])==start and int(q["end"])==start+t
        start+=t
    assert start==n
    print("verified",len(frames),"primary comparisons",n,"frames")
    for m in SENSORS:
        subset=[q for q in frames if q["sensor"]==m]
        edges=[100*(int(q["fixed"])-int(q["broken"]))/int(q["valid"])for q in subset]
        print(m,sum(e>0 for e in edges),"wins",sum(e<0 for e in edges),"losses")
        for a in (min(edges),max(edges)):
            q=subset[edges.index(a)]
            line,=[r for r in order if r["kind"]=="view"and r["sensor"]==m and
                    r["path"]==q["path"]and r["position"]==q["position"]]
            print(q["path"],q["position"],round(int(line["first"])/fps,2),round(a,3))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
