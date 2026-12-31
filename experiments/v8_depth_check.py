"""Check the 74 frozen readout studies, including matched external files and original RGB checksums."""
import argparse
import csv
import io
from statistics import mean
from experiments.v8_check import HERE,table,index
from experiments.v8_cost_check import TUM
from experiments.v8_ray_check import LAPS

MODES=("expected","ray","median","median_ray","peak","band","band_ray","thin_ray","tempered")
ANCHORS={"initial":"map","dual":"separate","polished":"small2304"}


def verify():
    ref=index(table(HERE/"residual_score.csv"),"scene arm")
    profile=index(table(HERE/"color_read.csv"),"scene arm")
    history=index(table(HERE/"ray_panel.csv"),"scene arm")
    timed=index(table(HERE/"deployment_score.csv"),"scene arm")
    cases={(s,"odds"):r for (s,a),r in ref.items()if a=="odds_11"}
    cases.update({(s,"object"):r for (s,a),r in profile.items()if a=="joint_11__plain4"})
    cases.update({(s,k):history[s,a]for k,a in ANCHORS.items()for s in LAPS})
    cases.update({(s,a):r for (s,a),r in timed.items()if a.startswith(("go_","odds_"))})
    checks=index(table(HERE/"depth_audit.csv"),"scene field")
    data=index(table(HERE/"depth_modes.csv"),"scene field method")
    assert len(cases)==74 and cases.keys()==checks.keys()
    assert set(data)=={(s,k,a)for s,k in cases for a in MODES}
    t,=table(HERE/"depth_synthetic.csv")
    assert abs(float(t["centre"])-1.45/.85)<1.e-5 and float(t["two_mode"])==2.
    assert abs(float(t["inclined"])-float(t["analytic"]))<1.e-5
    for (s,k),expected in cases.items():
        q=checks[s,k]
        assert expected["views"]==q["views"] and expected["sse"]==q["sse"]
        assert int(q["samples"])>0 and int(q["depth_gt_mm"])==int(q["alpha_gt_milli"])==0
        for a in MODES:
            r=data[s,k,a]
            for key in ("views","hits","edge","valid","miss","r3_n","r7_n","obj3_n","obj7_n"):
                assert r[key]==expected[key]
            if a=="expected":
                for key in ("ok10","ok2","edge10","close","distant","r3_hit","r7_hit","obj3_hit","obj7_hit"):
                    assert r[key]==expected[key]
            assert int(r["ok10"])-int(expected["ok10"])==int(r["gain"])-int(r["harm"])
            assert int(r["valid"])==sum(int(r[i])for i in ("ok10","miss","close","distant"))
            for prefix in ("obj3","obj7","r3","r7","long"):
                assert 0<=int(r[prefix+"_hit"])<=int(r[prefix+"_n"])
    print("audited",len(checks),"files",len(data),"rows",sum(int(r["samples"])for r in checks.values()),"samples")
    return data


def aggregate(data):
    sets={"timed_go":[(s,"go_"+str(j))for s in TUM for j in range(4)],
          "timed_odds":[(s,"odds_"+str(j))for s in TUM for j in range(4)],
          "public":[(s,k)for s,k,a in data if a=="expected"and k=="odds"and s not in LAPS],
          "objects":[(s,k)for s,k,a in data if a=="expected"and k=="object"]}
    sets.update({"corridor_"+k:[(s,k)for s in LAPS]for k in (*ANCHORS,"odds")})
    assert len(sets["public"])==22 and len(sets["objects"])==8
    for group,files in sets.items():
        for name in MODES:
            rows=[data[*item,name]for item in files]
            def total(key):
                return sum(int(r[key])for r in rows)
            def rate(key):
                if group.startswith("corridor_"):
                    return 100*total(key)/total("valid")
                return mean(100*int(v[key])/int(v["valid"])for v in rows)
            values={key+"_pct":rate(key)for key in ("ok10","ok2","close","distant","miss")}
            scores={key:total(key)for key in ("views","valid","gain","harm","long_n","long_hit","edge","edge10",
                                            "r3_n","r3_hit","r7_n","r7_hit","obj3_n","obj3_hit","obj7_n","obj7_hit")}
            yield dict(group=group,method=name,files=len(files),**values,**scores)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    target=HERE/"depth_summary.csv"
    rows=list(aggregate(verify()))
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload=stream.getvalue().encode()
    if parser.parse_args().check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("summary",len(rows))
