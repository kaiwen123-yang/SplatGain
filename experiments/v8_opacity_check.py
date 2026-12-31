"""Reconcile write-time protection, exact transition counts and tests at other cameras."""
from math import log10
from statistics import mean
import argparse
import csv
import io
from experiments.v8_check import HERE,table,index
from experiments.v8_ray_check import LAPS
from experiments.v8_cost_check import QUALITY


METHODS=("separate","step","half","agreed","bounded","permuted")


def validate():
    inputs=index(table(HERE/"opacity_write.csv"),"scene field arm")
    result=index(table(HERE/"opacity_score.csv"),"scene field arm")
    old=index(table(HERE/"ray_panel.csv"),"scene arm")
    new=index(table(HERE/"residual_score.csv"),"scene arm")
    expected=[(s,"odds")for s,a in new if a=="odds_11"]+[(s,k)for k in ("dual","polished")for s in LAPS]
    assert len(expected)==31
    assert set(inputs)=={(s,k,m)for s,k in expected for m in METHODS}
    assert set(result)=={(s,k,m)for s,k in expected for m in ("compact",*METHODS)}
    for s,k in expected:
        before=result[s,k,"separate"]
        origin=new[s,"odds_11"]if k=="odds"else old[s,"separate" if k=="dual"else"small2304"]
        for f in ("ok2","ok10","close","miss","distant","edge10","sse","r3_hit","r7_hit"):
            assert before[f]==origin[f]
        for a in METHODS:
            record=inputs[s,k,a]
            row=result[s,k,a]
            assert all(record[key]==inputs[s,k,"separate"][key]for key in ("valid","frames","size","points"))
            assert int(record["size"])==148+20*int(record["points"])
            assert int(record["up"])+int(record["down"])<=int(record["points"])
            assert int(record["ok10"])-int(inputs[s,k,"separate"]["ok10"])==int(record["gain"])-int(record["harm"])
            assert int(row["ok10"])-int(before["ok10"])==int(row["vs_fix"])-int(row["vs_break"])
            for v in (record,row):
                assert int(v["valid"])==sum(int(v[p])for p in ("ok10","close","distant","miss"))
            assert int(row["valid"])==int(before["valid"])
            assert abs(10*log10(255**2*int(row["channels"])/int(row["sse"]))-float(row["psnr"]))<1.e-8
        for f in ("up","down","amount"):
            assert inputs[s,k,"bounded"][f]==inputs[s,k,"permuted"][f]
    return inputs,result,expected


def aggregates():
    x,y,scenes=validate()
    for key in ("public","dual","odds","polished"):
        for a in METHODS:
            selected=[(s,k,a)for s,k in scenes if ((s not in LAPS)if key=="public"else(k==key and s in LAPS))]
            assert len(selected)==(22 if key=="public"else 3)
            def total(q,col):
                return sum(int(q[v][col])for v in selected)
            def weighted(col):
                if key=="public":
                    return mean(float(y[v][col])for v in selected)
                if col.endswith("_pct"):
                    return 100.*total(y,col[:-4])/total(y,"valid")
                if col=="psnr":
                    return 10*log10(255**2*total(y,"channels")/total(y,"sse"))
                return sum(float(y[v][col])*int(y[v]["views"])for v in selected)/total(y,"views")
            yield dict(group=key,method=a,maps=len(selected),source_valid=total(x,"valid"),
                       source_gain=total(x,"gain"),source_harm=total(x,"harm"),
                       source_lost=total(x,"lost_surface"),valid=total(y,"valid"),
                       fixed=total(y,"vs_fix"),broken=total(y,"vs_break"),
                       new_front_vs_compact=total(y,"new_front"),votes=sum(int(y[v]["vs_fix"])>int(y[v]["vs_break"])for v in selected),
                       **{k:weighted(k)for k in QUALITY})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    dest=HERE/"opacity_summary.csv"
    rows=list(aggregates())
    text=io.StringIO()
    w=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b=text.getvalue().encode()
    if parser.parse_args().check:
        assert b==dest.read_bytes()
    else:
        dest.write_bytes(b)
    print("paired opacity checks",len(rows))
