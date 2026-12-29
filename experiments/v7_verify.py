"""Final counter reconciliation and fresh-sequence identity checks. No data downloads."""
import argparse
import os
import math
import json
from pathlib import Path
from statistics import mean
from experiments.v7_results import TRIALS,PUBLIC,verify_group,read,sha,maps,subset,METRICS
from experiments.v7_compare import SCENES,assay

SUPPLIED=("bike","wing","fan")
TRACKED=("2_flowerbouquet","3_structure_texture_far","3_teddy")
PANEL=SUPPLIED+TRACKED
KINDS="joint pooled outer both".split()
KEYS=[f"{k}_{j}"for j in TRIALS for k in KINDS]
SWITCH="fixed retain nobirth mute neutral blank".split()
FRESH=["v6","geometry",*KEYS,*SWITCH,"links","light","adaptive"]
GUARD=[*KEYS,"fixed","nobirth","retain","mute","neutral","wrongpose","blank","shuffled_11","unlabelled_11",
       "geometry","without","conserve","low","fastmask"]


def visibility(d,root):
    subset(d,root,"guarded",SCENES+("1_desk","cables_1","lap1","lap2","lap3"),("direct","prior"),13)
    subset(d,root,"boundary",SCENES,("direct",),25)
    for stage in ("guarded","boundary"):
        assay(d,stage,root)


def fresh(d,root=None):
    idx=lambda k:{q["scene"]:q for q in read(d/("fresh_"+k+".csv"))}
    info=idx("inputs")
    ext=idx("external")
    refs=idx("queries")
    table=read(d/"fresh_scores.csv")
    scores={(q["scene"],q["arm"]):q for q in table}
    files=read(d/"fresh_fields.csv")
    fields={(q["scene"],q["arm"]):q for q in files}
    assert set(info)==set(ext)==set(refs)==set(PANEL)
    assert len(table)==len(scores)==6*(len(FRESH)+2)
    assert len(files)==len(fields)==6*len(FRESH)
    assert sum(int(q["writes"])for q in info.values())==815
    if root:
        for stage,n in (("fresh",6),("transfergo",6),("newmaps",7),("freshscore",6)):
            verify_group(root,stage,n)
    net={(q["kind"],q["seed"]):q["weights"]for q in read(d/"anchor_training.csv")}
    for s in PANEL:
        assert info[s]["provided"]==str(int(s in SUPPLIED))
        assert ext[s]["valid"]==ext[s]["exact"]=="1"
        assert ext[s]["writes"]==ext[s]["paired"]==ext[s]["keyframes"]==info[s]["writes"]
        assert all(ext[s][k]==info[s][k] for k in ("sensor","camera"))
        assert max(float(ext[s][k])for k in ("max_m","max_rad"))<1.e-6
        assert refs[s]["queries"]==info[s]["queries"]
        if root:
            from experiments.v7_external import artifact
            assert sha(artifact(s))==ext[s]["field"]
            local=root/"fresh"/"panel"
            file=local/"results"/("panel_"+s+".csv")
            assert read(file)==[scores[s,k]for k in ["compact","go",*FRESH]]
            assert all(refs[s][k]==str(v)for k,v in json.loads((local/"results"/(s+".json")).read_text()).items())
        for k in FRESH:
            r=fields[s,k]
            if k not in ("v6","geometry"):
                a,j=k.split("_")if k in KEYS else ("joint","11")
                assert r["model"]==net[a,j]
            assert int(r["size"])==int(r["points"])*20+72
            assert int(r["refit"])==0 or (k=="adaptive"and int(r["refit"])==24)
            if k=="adaptive" and r["refit"]=="0":
                assert fields[s,"joint_11"]["field"]==r["field"]
            if root:
                assert sha(local/"maps"/s/(k+".sgx"))==r["field"]
        origin=scores[s,"compact"]
        for k in ("compact","go",*FRESH):
            q=scores[s,k]
            for key in ("valid","edge","channels","r3_n","r7_n","obj3_n","obj7_n","views","lost"):
                assert q[key]==origin[key]
            assert q["views"]==refs[s]["queries"] and q["lost"]==refs[s]["lost"]
            v=lambda key:float(q[key])
            assert v("net")==v("gained")-v("harmed")==v("ok10")-int(origin["ok10"])
            assert v("valid")==v("ok10")+v("miss")+v("close")+v("distant")==v("hits")+v("miss")
            assert abs(10*math.log10(65025*v("channels")/v("sse"))-v("psnr"))<1.e-8
            assert abs(100*v("abs_m")/v("hits")-v("mae_cm"))<1.e-8
            for key in ("ok2","ok10","edge10","close","miss","distant"):
                assert abs(100*v(key)/v("edge"if key=="edge10"else "valid")-v(key+"_pct"))<1.e-7
            assert all(0<=v(key+"_hit")<=v(key+"_n")for key in ("r3","r7","obj3","obj7"))
    for g in (TRACKED,SUPPLIED):
        print("new",g,"query/lost",*[sum(int(refs[s][k])for s in g)for k in ("queries","lost")])
        for a in ["compact","go","v6","geometry",*KINDS,*SWITCH,"links","light","adaptive"]:
            arms=[a+"_"+str(j)for j in TRIALS] if a in KINDS else [a]
            rows=[scores[s,k]for s in g for k in arms]
            print(a,*[round(mean(float(t[k])for t in rows),6)for k in METRICS],
                  *[round(sum(int(t[k])for t in rows)/len(arms),2)
                    for k in ("obj3_hit","obj3_n","obj7_hit","obj7_n","net")])
    print("total readouts",sum(int(r["views"])for r in table))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=["guard","veto","fresh"],default="fresh")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results" if root else PUBLIC
    if opt.part=="guard":
        visibility(d,root)
    elif opt.part=="veto":
        maps(d,root,"veto",GUARD)
        assay(d,"veto",root)
    else:
        fresh(d,root)
