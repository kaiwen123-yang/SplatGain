"""Check the three-point overlays against the same 15 physical input maps."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean
from experiments.v9_check import HERE,OLD,index,table,emit,pct
from experiments.v9_witness_check import SEGMENTS,READS,LAPS,groups
from experiments.v8_real_grid_check import metric

WRITE=("centre","fixed","individual","shared","shared_zero","displaced","half","confirmed")
ARMS=("base",*WRITE,"shared_front","shared_strict")


def verify():
    out=index(table(HERE/"strip_write.csv"),"scene arm",[SEGMENTS,WRITE])
    result=index(table(HERE/"strip_read.csv"),"scene arm reader",[SEGMENTS,ARMS,READS])
    old=index(table(OLD/"support_field_read.csv"),"scene width arm reader")
    for (s,k),v in out.items():
        assert all(isfinite(float(x))for key,x in v.items()if key not in ("scene","arm"))
        h=out[s,"shared"]
        for field in ("source_frames","base_size","proposed","budget","motion_groups"):
            assert v[field]==h[field]
        n=min(int(v["budget"]),int(v["proposed"]))
        assert int(v["selected"])==(max(1,n//2)if k=="half"else n)
        assert int(v["bytes"])==72+60*int(v["selected"])
        assert 0<=int(v["multi"])<=int(v["complete"])<=int(v["selected"])
        assert int(v["active"])==int(v["complete"if k=="confirmed"else"selected"])
        if k=="confirmed":
            assert all(v[key]==h[key]for key in h if key not in ("arm","active"))
        if k not in ("shared","half","individual","confirmed"):
            assert int(v["turned"])==0
    for (s,a,m),v in result.items():
        r=old[s,"160"if s in LAPS else "640","mass",m]
        assert all(v[k]==r[k]for k in ("views","valid","edge","r3_n","r7_n","long_n"))
        if a=="base":
            assert all(v[k]==r[k]for k in ("sse","ok10","ok2","miss","close","distant","r3_hit","r7_hit"))
        assert int(v["valid"])==int(v["hits"])+int(v["miss"])
        assert int(v["hits"])==sum(int(v[k])for k in ("close","ok10","distant"))
        assert int(v["ok10"])-int(r["ok10"])==int(v["gain"])-int(v["harm"])
        assert int(v["gain"])<=int(v["kept"])<=int(v["changed"])-int(v["harm"])
        assert int(v["new_near"])<=int(v["changed"])-int(v["kept"])
        assert all(isfinite(float(x))for k,x in v.items()if k not in ("scene","arm","reader")and x!="")
        assert (v["ssim"]==v["lpips"]=="")==(m=="band_ray")
        assert abs(10*log10(3*480*640*int(v["views"])*255**2/int(v["sse"]))-float(v["psnr"]))<1.e-8
    print("verified",len(out),len(result))
    return out,result


def summary(entries,result):
    for g,scenes,src in groups():
        if src!="write":
            continue
        for a,m in product(ARMS,READS):
            tag="shared" if a.startswith("shared_")and a!="shared_zero"else a
            raw=[entries[s,tag]for s in scenes]if a!="base"else []
            q=[result[s,a,m]for s in scenes]
            def total(k):
                return sum(int(v[k])for v in q)
            yield dict(group=g,arm=a,reader=m,scenes=len(q),views=total("views"),
                   **{k:sum(int(v[k])for v in raw)for k in ("bytes","selected","complete","active","multi","turned")},
                   **{k:mean(metric(v,k)for v in q)for k in ("ok10","ok2","miss","close","distant","edge10","r3","r7","psnr")},
                   **{k:mean(metric(v,k)for v in q)if m=="expected"else""for k in ("ssim","lpips")},
                   **{k:total(k)for k in ("gain","harm","changed","new_near","r3_hit","r7_hit")},
                   retained=pct(total("kept"),total("changed")),
                   wins=sum(int(v["gain"])>int(v["harm"])for v in q),
                   r3_wins=sum(int(v["r3_hit"])>int(result[v["scene"],"base",m]["r3_hit"])for v in q))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    emit("strip_summary",summary(*verify()),p.parse_args().check)
