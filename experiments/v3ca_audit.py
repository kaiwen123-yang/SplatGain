"""Independently tally the observation test and match its denominator to the delivered fields."""
from pathlib import Path
import json
from itertools import product
from experiments.v3bd_audit import read

ROOT=Path(__file__).resolve().parents[1]/"results"
SCENES=("vista","vista_new","vista_b3","meeting","office")
MODES=("main","quarter","unit")
RADII=("3","7")
LEVELS=("native","subsample")
CAMERAS=("given","updated")


def audit():
    cases=read(ROOT/"v3ca/held.csv")
    allrows=read(ROOT/"v3ca/sources.csv")
    summary=read(ROOT/"v3ca/summary.csv")
    maps=read(ROOT/"v3bx/scores.csv")
    key=lambda q:(q["scene"],q["mode"],q["radius"],int(q["index"]))
    expected={(s,m,r,i) for s,m,r in product(SCENES,MODES,RADII)
              for i in range(3,48 if s=="vista" else 24,4)}
    rows={key(q):q for q in cases}
    raw={(*key(q),q["method"],q["poses"]):q for q in allrows}
    assert len(rows)==len(cases)==216 and set(rows)==expected
    assert len(raw)==len(allrows)==864 and set(raw)=={(*k,a,c) for k,a,c in product(expected,LEVELS,CAMERAS)}
    values=list(allrows[0])[7:]
    for (s,m,r,i),item in rows.items():
        n=int(item["n"])
        assert item["n"]==rows[s,"main",r,i]["n"]
        assert (not item["held_sensor"])==(s in ("meeting","office"))
        assert all(0<=int(item[k] or 0)<=n for k in ("held_sensor","ref_subsample","ref_half"))
        for a,c in product(LEVELS,CAMERAS):
            q=raw[s,m,r,i,a,c]
            assert n==int(q["n"])
            x={k:int(q[k]) for k in values}
            assert all(0<=v<=n for v in x.values())
            assert x["strict_2cm"]<=x["strict_shape"]<=x["loose_shape"]<=x["depth_shape"]<=x["joint_depth"]
            assert x["two_frames"]<=x["strict_shape"]<=x["all_mixed"]<=x["center_any"]
    ledger={}
    for s,m,r in product(SCENES,MODES,RADII):
        field,=[q for q in maps if q["scene"]==s and q["mode"]==m and q["arm"]=="au4"]
        group=[q for q in cases if key(q)[:3]==(s,m,r)]
        assert sum(int(q["n"]) for q in group)==int(field["object_r"+r+"_count"])
    index={(q["mode"],q["radius"],q["method"],q["poses"]):q for q in summary}
    assert len(index)==len(summary)==24
    for m,r,a,c in product(MODES,RADII,LEVELS,CAMERAS):
        g=[v for (s,i,j,t,b,d),v in raw.items() if (i,j,b,d)==(m,r,a,c)]
        assert len(g)==36
        for k in ("n",*values):
            assert sum(int(z[k]) for z in g)==int(index[m,r,a,c][k])
    for r in RADII:
        group=[q for q in cases if q["mode"]=="main" and q["radius"]==r]
        stats={k:sum(int(v[k] or 0) for v in group) for k in ("n","held_sensor","ref_subsample","ref_half")}
        stats["sensor_n"]=sum(int(v["n"]) for v in group if v["held_sensor"])
        stats["by_scene"]={s:{k:sum(int(t[k]) for (sc,m,r0,i,a,c),t in raw.items()
                        if (sc,m,r0,a,c)==(s,"main",r,"native","updated")) for k in ("n",*values)} for s in SCENES}
        ledger[r]=stats
    return dict(source_rows=len(raw),held_rows=len(rows),nominal=ledger)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(),indent=2,allow_nan=False))
