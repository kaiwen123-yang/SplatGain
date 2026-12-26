"""Which scheduled writes exist? Publish only the binary availability by index."""
from pathlib import Path
from experiments.eth_data import ROOT,PUB,read,publish,digest


def extract(scene):
    clocks = {}
    for name,path in (("reference","known"),("initial","sensor"),("sparse","adjusted/sensor"),
                      ("extended","extended/sensor"),("relaxed","relaxed/sensor")):
        p = ROOT/path
        report, = read(p/"reports"/(scene+".csv"))
        f = p/"tracks"/(scene+".csv")
        assert digest(f)==report["track"]
        data = read(f)
        assert [int(x["index"]) for x in data]==list(range(0,int(report["frames"]),8))
        state = [int(bool(x["T_wc"])) for x in data]
        assert len(state)==int(report["scheduled"]) and sum(state)==int(report["written"])
        clocks[name] = state
    assert clocks["extended"]==clocks["relaxed"]
    assert len({len(v) for v in clocks.values()})==1
    return [dict(scene=scene,frame=i*8,**{k:v[i] for k,v in clocks.items() if k!="relaxed"})
            for i in range(len(clocks["extended"]))]


if __name__=="__main__":
    rows = extract("large_loop_1")+extract("camera_shake_1")
    assert len(rows)==229
    publish(PUB/"reverse","availability",rows)
