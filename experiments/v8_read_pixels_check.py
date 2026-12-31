"""Verify the scope of single-view and grouped colour differences from exported counts."""
from experiments.v8_check import HERE,index,table
from experiments.v8_color_clock_check import TUM,RUNS


def check():
    rows=index(table(HERE/"read_pixels.csv"),"scene rep",[TUM,RUNS])
    one=index(table(HERE/"read_verified.csv"),"scene arm rep")
    batch=index(table(HERE/"color_clock_score.csv"),"scene arm")
    for (s,j),r in rows.items():
        v=one[s,"vector",j]
        q=batch[s,"vector_"+j]
        assert r["sse_batch"]==q["sse"] and r["sse_single"]==v["sse"]
        assert r["views"]==q["views"]==v["views"] and q["channels"]==r["channels"]
        assert int(r["sse_single"])-int(r["sse_batch"])==int(v["sse_difference"])
        assert r["centres"]==r["centre_only"]==r["after_serial"]=="0"
        assert r["pixels"]==r["different"]==r["absolute"]==r["serial_colour"]==r["after_centre"]
        assert 0<int(r["pixels"])<=4 and int(r["worst"])==1
        assert abs(int(v["sse_difference"]))<=509*int(r["pixels"])
    total=lambda k:sum(int(v[k])for v in rows.values())
    assert total("different")==77 and total("channels")==597196800 and total("views")==648
    print("pixel checks",len(rows),total("views"),total("channels"),total("different"))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
