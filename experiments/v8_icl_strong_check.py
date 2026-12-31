"""Check the strengthened external control, common depth estimators and direct mesh distances."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean

from experiments.v8_check import HERE,table,index
from experiments.v8_icl_input_check import IDS,SENSORS,LABELS
from experiments.v8_joint_check import output
from experiments.v8_depth_check import MODES

SUBSETS=("all","active","opaque")
PRIMARY=tuple(j+"_"+noise+"_intact_natural" for j,noise in product(IDS,SENSORS))
BASIC=("go160","ours160","base160","joint160")
EXTRA=("go320","go640")
OTHER=("source","source_joint")
GROUPS={"factorial":LABELS,"intact":PRIMARY,**{k:tuple(x for x in PRIMARY if f"_{k}_"in x) for k in SENSORS}}
RAW={"go160":("external","go"),"ours160":("dense","separate"),
     "joint160":("dense","full_joint_11"),"base160":("dense","base__separate")}


def verify():
    high=index(table(HERE/"icl_high.csv"),"scene")
    ext=index(table(HERE/"icl_go.csv"),"scene")
    original=index(table(HERE/"icl_score.csv"),"scene family arm")
    zones=index(table(HERE/"icl_zones.csv"),"scene family arm group")
    raw=index(table(HERE/"icl_readers.csv"),"scene model reader")
    surface=index(table(HERE/"icl_geometry.csv"),"scene model subset")
    sparse=index(table(HERE/"icl_fields.csv"),"scene arm")
    dense=index(table(HERE/"icl_dense.csv"),"scene arm")
    assert len(high)==16 and len(raw)==1296 and len(surface)==624
    for s in LABELS:
        models=BASIC+(EXTRA if s in PRIMARY else ())
        fixed=original[s,"dense","separate"]
        for a in models:
            if a in EXTRA:
                r=high[s+"_"+a[2:],]
                assert r["exact"]==r["valid"]==r["complete"]==r["clean"]=="1"
                assert r["writes"]==r["reported"]==r["keyframes"]==ext[s,]["writes"]
                assert max(float(r[k])for k in ("max_m","max_rad"))<1.e-6
            base=raw[s,a,"expected"]
            if a in BASIC:
                v=original[s,*RAW[a]]
                assert all(base[k]==v[k] for k in ("sse","ok10","ok2","close","distant","edge","miss","r3_hit","r7_hit"))
                mesh=zones[s,*RAW[a],"mesh"]
                assert base["mesh10"]==mesh["ok10"] and base["mesh_valid"]==mesh["valid"]and base["mesh2"]==mesh["ok2"]
            for m in MODES:
                row=raw[s,a,m]
                assert all(row[k]==fixed[k] for k in ("valid","views","channels","edge","r3_n","r7_n"))
                assert all(row[k]==base[k] for k in ("miss","sse","psnr","ssim","lpips","mesh_valid"))
                assert 0<=int(row["r3_hit"])<=int(row["r3_n"])
                assert 0<=int(row["r7_hit"])<=int(row["r7_n"])
                assert abs(10.*log10(int(row["channels"])*255**2/int(row["sse"]))-float(row["psnr"]))<1.e-8
                assert int(row["ok10"])-int(base["ok10"])==int(row["gain"])-int(row["harm"])
                assert int(row["valid"])==sum(int(row[k])for k in ("ok10","miss","distant","close"))
        for a in (*models,*OTHER):
            if a.startswith("go"):
                point_count=int((ext[s,]if a=="go160"else high[s+"_"+a[2:],])["points"])
            elif a in OTHER:
                point_count=int(sparse[s,"separate"]["points"])
            else:
                point_count=sum(int(dense[s,RAW[a][1]][k])for k in ("old","new"))
            assert point_count==int(surface[s,a,"all"]["points"])
            for selector in SUBSETS:
                v=surface[s,a,selector]
                assert all(isfinite(float(x)) and float(x)>=0. for k,x in v.items() if k not in ("scene","model","subset"))
                n=int(v["points"])
                assert 0<n<=point_count
                assert int(v["spill"])<=int(v["centre2"])<=int(v["centre5"])<=int(v["centre10"])<=n
                assert int(v["flank10"])<=4*n
                assert int(v["recall2"])<=int(v["recall5"])<=int(v["recall10"])<=int(v["reference"])
                assert v["reference"]==surface[s[0]+"_clean_intact_natural","ours160","all"]["reference"]
                point_count=n
    return raw,surface


def projection(group,sites,label,rows):
    def rate(k,n="valid"):
        return mean(100.*int(v[k])/int(v[n])for v in rows)
    return dict(group=group,model=label,reader=rows[0]["reader"],conditions=len(sites),
      **{k:rate(k)for k in ("ok10","ok2","close","distant","miss")},
      edge10=rate("edge10","edge"),mesh10=rate("mesh10","mesh_valid"),mesh2=rate("mesh2","mesh_valid"),
      **{k:mean(float(v[k])for v in rows)for k in ("psnr","ssim","lpips")},
      **{f"r{q}_pct":rate(f"r{q}_hit",f"r{q}_n")for q in (3,7)},
      r3_total=sum(int(r["r3_n"])for r in rows),r3_hits=sum(int(r["r3_hit"])for r in rows))


def summarize(raw):
    for g,sites in GROUPS.items():
        for a,k in product(BASIC if g=="factorial" else (*BASIC,*EXTRA),MODES):
            yield projection(g,sites,a,[raw[s,a,k]for s in sites])


def spatial(surface):
    for g,sites in GROUPS.items():
        for a,q in product((*BASIC,*OTHER)if g=="factorial"else(*BASIC,*OTHER,*EXTRA),SUBSETS):
            rows=[surface[s,a,q]for s in sites]
            def rate(k,n="points",scale=100.):
                return mean(scale*float(v[k])/int(v[n])for v in rows)
            yield dict(group=g,model=a,subset=q,conditions=len(sites),points=mean(int(v["points"])for v in rows),
              **{k:rate(k)for k in ("centre2","centre5","centre10","spill")},
              flank10=rate("flank10",scale=25.),**{k:rate(k,"reference")for k in ("recall2","recall5","recall10")},
              centre_mm=rate("centre_cap_m",scale=1000.),reference_mm=rate("reference_cap_m","reference",1000.),
              **{k:mean(float(v[k])for v in rows)for k in ("median_mm","axis_median_mm","axis_p90_mm")})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    a,b=verify()
    output("icl_reader_summary",summarize(a),args.check)
    output("icl_geometry_summary",spatial(b),args.check)
