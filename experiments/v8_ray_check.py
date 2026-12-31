"""Independent arithmetic on published aggregates, without access to any query imagery."""
from itertools import product
import math
from experiments.v8_check import ROOT, HERE, table, index

KINDS = ("joint", "plain", "pool", "outer")
SEEDS = ("11", "29", "47")
ARMS = ("analytic", *(f"{k}_{n}" for n in SEEDS for k in KINDS), "mute", "fixed", "nobias", "swap", "mismatch")
LAPS = ("lap1", "lap2", "lap3")


def audit():
    learn = index(table(HERE/"ray_learn.csv"), "kind seed step",
                  [KINDS, SEEDS, tuple(str(i) for i in range(120, 1441, 120))])
    trials = index(table(HERE/"ray_check.csv"), "kind seed", [KINDS, SEEDS])
    for key, r in trials.items():
        assert all(r[k] == x for k, x in learn[(*key, "1440")].items())
        assert int(r["parameters"]) == 42600286 and int(r["rows"]) == 8640
        assert 0 < int(r["chosen"]) <= int(r["comparable"]) == 2621
        assert 0 < int(r["kept"]) <= int(r["supported"]) == 106263
        assert 0 < int(r["rejected"]) <= int(r["negative"]) == 3217
    src = index(table(HERE/"mapping_inputs.csv"), "scene")
    scenes = tuple(s for s, in src)
    assert len(scenes) == 19
    assert all(s in scenes for s in LAPS)
    made = index(table(HERE/"ray_write.csv"), "scene arm", [scenes, ARMS])
    for (s, _), r in made.items():
        record = src[s,]
        assert int(r["size"]) == 148 + 20*(int(record["old"]) + int(record["new"]))
        for layer in ("old", "new"):
            assert 0 <= int(r[layer]) <= int(record["used_" + layer]) <= int(record[layer])
    raw = table(HERE/"ray_panel.csv")
    assert len(raw) == 411
    rows = index(raw, "scene arm")
    prior = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"] == "compact"}
    for s in scenes:
        names = ["compact", "standard", "separate", *ARMS]
        if s in LAPS:
            names += ["map", "marginal768", "small2304", "local2304"]
        check(rows, s, names, prior[s])
    for kind, seed in product(KINDS, SEEDS):
        key = kind+"_"+seed
        print(key, "public mean", round(sum(float(rows[s, key]["ok10_pct"]) for s in scenes if s not in LAPS)/16., 6),
              "corridor net", sum(int(rows[s, key]["vs_fix"]) - int(rows[s, key]["vs_break"]) for s in LAPS))
    return rows


def check(rows, s, names, prior):
    assert set(a for site,a in rows if site == s) == set(names)
    base = rows[s, "compact"]
    ref = rows[s, "separate"]
    for k in ("ok2", "ok10", "sse", "miss", "close", "distant", "r3_hit", "r7_hit", "obj3_hit", "obj7_hit"):
        assert prior[k] == base[k], (s, k)
    for a in names:
        r = rows[s, a]
        for k in ("views", "lost", "channels", "valid", "r3_n", "r7_n", "obj3_n", "obj7_n", "edge"):
            assert prior[k] == r[k]
        assert int(r["valid"]) == sum(int(r[k]) for k in ("ok10", "close", "distant", "miss"))
        assert int(r["net"]) == int(r["gained"])-int(r["harmed"]) == int(r["ok10"])-int(base["ok10"])
        if a not in ("map", "compact", "marginal768", "small2304", "local2304", "standard"):
            assert int(r["ok10"]) - int(ref["ok10"]) == int(r["vs_fix"]) - int(r["vs_break"])
        for k in ("ok10", "ok2", "close", "distant", "miss"):
            assert abs(float(r[k+"_pct"])-100*int(r[k])/int(r["valid"])) < 1.e-9
        assert abs(float(r["psnr"])-10*math.log10(255**2*int(r["channels"])/int(r["sse"]))) < 1.e-9
        for key in ("r3", "r7", "obj3", "obj7"):
            assert 0 <= int(r[key+"_hit"]) <= int(r[key+"_n"])
        assert all(math.isfinite(float(v)) for k,v in r.items() if k not in ("scene", "arm") and v)


def exposure():
    base = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"] == "compact"}
    data = index(table(HERE/"exposure_map.csv"), "scene arm")
    src = index(table(HERE/"exposure_source.csv"), "scene arm step")
    assert len(src) == 133 and len(data) == 228
    fields = ("analytic", "joint_11", "plain_11", "pool_11", "outer_11")
    arms = ("compact", "separate", "remove", "shape", "geometry", "combined", "twice",
            *(a+"_adjusted" for a in fields))
    for s in base:
        check(data, s, arms, base[s])
        for arm, step in (("separate", "1"), ("separate", "2"), *((k, "1") for k in fields)):
            a = src[s, arm, step]
            assert int(a["used"]) == min(32, int(a["frames"]))
            assert int(a["old_ok"]) <= int(a["valid"])
            assert int(a["fixed"]) <= int(a["new_ok"])
            assert int(a["broken"]) <= int(a["old_ok"])
        for k in ("ok2", "ok10", "miss", "close", "distant", "obj3_hit", "obj7_hit"):
            assert data[s, "geometry"][k] == data[s, "combined"][k]
    print("verified 133 source readouts and 228 scored rows")


def rendered():
    anchors = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"] == "compact"}
    inputs = index(table(HERE/"mapping_inputs.csv"), "scene")
    rows = index(table(HERE/"rendered_panel.csv"), "scene arm")
    variants = ("mute", "fixed", "nobias", "swap", "misplace", "independent", "newonly", "oldonly")
    arms = (*(f"{k}_{n}" for n in SEEDS for k in KINDS), *variants)
    work = index(table(HERE/"rendered_cost.csv"), "scene arm", [anchors.keys(), arms])
    fits = index(table(HERE/"refit.csv"), "kind seed epoch", [KINDS, SEEDS, tuple(map(str, range(1, 9)))])
    for (_, _, epoch), record in fits.items():
        assert int(record["step"]) == int(epoch)*60 and int(record["params"]) == 42611050
        assert all(math.isfinite(float(x)) for k, x in record.items() if k != "kind")
    for s, anchor in anchors.items():
        check(rows, s, [*arms, "compact", "separate"], anchor)
        for a in arms:
            info = work[s, a]
            for key in ("old", "new"):
                assert int(info[key]) <= int(inputs[s,]["used_"+key])
            assert int(info["size"]) == 148 + 20*sum(int(inputs[s,][k]) for k in ("old", "new"))
    print("checked", len(work), "new trained maps and", len(rows), "readouts")


def boundary():
    previous = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"]=="compact"}
    phases = ("scan","transfer")
    records = [v for p in phases for v in table(HERE/f"boundary_{p}_build.csv")]
    arms = ("unchecked", "round", "tiny", "contour")
    files = index(records, "scene arm", [previous.keys(), arms])
    rows = index([v for p in phases for v in table(HERE/f"boundary_{p}_map.csv")], "scene arm")
    sizes = {r["scene"]:int(r["size"]) for r in table(HERE/"ray_write.csv") if r["arm"]=="analytic"}
    for s, base in previous.items():
        check(rows, s, ["compact", "separate", *arms, "front", "back", "near", "strict", "uncapped", "merged"], base)
        for k in arms:
            r = files[s,k]
            assert int(r["size"]) == sizes[s]
            for side in ("fore", "back"):
                available, stored, seen, many = [int(r[side+"_"+t]) for t in ("available", "stored", "supported", "multi")]
                assert available >= stored >= seen >= many >= 0
    print("checked", len(files), "equal-size contour files and", len(rows), "readouts")


def plane():
    previous = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"]=="compact"}
    scenes = ("vista", "vista_new", "vista_b3", "office", "bonn", "meeting")
    inputs = {r["scene"]:int(r["size"]) for r in table(HERE/"ray_write.csv")}
    versions = ("bare", "color", "slim", *(p+v for p in ("range","outline") for v in ("24","96","288")))
    maps = index(table(HERE/"plane_build.csv"), "scene arm", [scenes, versions])
    rows = index(table(HERE/"plane_map.csv"), "scene arm")
    versions2 = [a+"_"+b for a in versions for b in ("front", "near", "contour", "strict")]
    for s in scenes:
        check(rows, s, ["compact","separate",*versions2],previous[s])
        for a in versions:
            q = maps[s,a]
            assert int(q["size"]) == inputs[s]
            assert 0 < float(q["inlier_fraction"]) <= 1 and int(q["active"]) > 0
    for k, v in (("obj3_n",2330), ("obj7_n",11599), ("obj3_hit",166), ("obj7_hit",1943)):
        assert sum(int(rows[s, "outline24_near"][k]) for s in scenes) == v
    print("checked", len(maps), "plane files and", len(rows), "readouts")


def transfer():
    src = index(table(HERE/"support_make.csv"), "scene")
    signed = table(HERE/"support_read.csv")
    rows = index(signed, "scene arm")
    assert len(src) == 24 and len(signed) == 88
    valid = {s for (s,), r in src.items() if r["cohort"]=="internal"}
    assert valid == {"cubicle_frame","kitchen_mantis","office_ship","outdoor_mouse"}
    assert set(r["scene"]for r in signed) == valid
    arms = [a+"_"+b for a,b in product(("bare","color","slim","range24","outline24"),
                                      ("front","near","contour","strict"))]
    for s in valid:
        check(rows,s,["compact","separate",*arms], rows[s, "compact"])
    assert sum(int(rows[s,"outline24_near"]["obj3_hit"]) for s in valid)==186
    print("checked inputs for",len(src),"objects and",len(signed),"internal readouts")


def contact():
    fit = index(table(HERE/"contact_fit.csv"), "kind seed epoch", [
        (*KINDS,"unscaled","unprotected"),SEEDS,tuple(map(str,range(1,19)))])
    for (_,_,epoch),r in fit.items():
        assert int(r["step"])==20*int(epoch) and int(r["parameters"])==42611050
        assert all(math.isfinite(float(v))for k,v in r.items() if k!="kind")
    inputs = index(table(HERE/"contact_data.csv"), "scene")
    sites = [s for (s,),r in inputs.items() if r["roles"]=="review"]
    assert len(sites)==8 and len(inputs)==28
    arms = (*(f"{k}_{n}" for k in (*KINDS,"unscaled","unprotected") for n in SEEDS),
            "nobias","mute","fixed","independent","swap","misplace","newonly","oldonly",
            *(k+"_wide" for k in KINDS))
    writes = index(table(HERE/"contact_write.csv"), "scene arm", [sites,arms])
    rows = index(table(HERE/"contact_read.csv"), "scene arm")
    anchors = {(r["scene"],r["arm"]):r for name in ("plane_map","support_read")
               for r in table(HERE/(name+".csv"))}
    for s in sites:
        check(rows,s,["compact","separate",*arms],anchors[s,"compact"])
        for k in ("ok10","sse","ok2","miss","obj3_hit","obj7_hit"):
            assert rows[s,"separate"][k]==anchors[s,"outline24_near"][k]
        for arm in arms:
            r=writes[s,arm]
            assert int(r["size"])==148+20*sum(int(inputs[s,][k])for k in ("old","front","rear"))
            if not arm.endswith("_wide"):
                assert int(r["front_seen"])==int(inputs[s,]["front_used"])
                assert int(r["rear_seen"])==int(inputs[s,]["rear_used"])
        assert writes[s,"newonly"]["old"]=="0" and writes[s,"oldonly"]["extra"]=="0"
    print("checked",len(fit),"training periods and",len(writes),"competitive maps")


def color():
    prior = index(table(HERE/"contact_read.csv"), "scene arm")
    scenes = {s for s,_ in prior}
    names = ("separate","joint_11","joint_29","joint_47","plain_11","pool_11","outer_11","unprotected_11")
    versions = ("plain","anchor")
    runs = index(table(HERE/"color_fit.csv"),"scene source method pass_number",
                 [scenes,names,versions,tuple("1234")])
    rows = index(table(HERE/"color_read.csv"), "scene arm")
    labels = [f"{a}__{p}{j}"for a in names for p in versions for j in (1,4)]
    for s in scenes:
        check(rows,s,["compact","separate",*labels],prior[s,"compact"])
        for a in labels:
            src = a.split("__")[0]
            for k in ("ok2","ok10","close","miss","distant","r3_hit","r7_hit","obj3_hit","obj7_hit",
                      "vs_fix","vs_break","gained","harmed"):
                assert rows[s,a][k]==prior[s,src][k]
    for (s,a,p,j),r in runs.items():
        assert int(r["exported"])==int(j in ("1","4"))
    print("checked",len(labels)*len(scenes),"geometry-locked recolorings")


def shared():
    kinds = ("shared","piece","pose","surface","wrong","pool","plain","outer")
    fit = index(table(HERE/"shared_fit.csv"),"kind seed epoch",
                [kinds,SEEDS,tuple(map(str,range(1,19)))])
    scenes = {r["scene"]for r in table(HERE/"contact_read.csv")}
    arms = [*(f"{k}_{n}" for n in SEEDS for k in kinds),"nobias","fixed","swap","mute",
            "misplace","independent","newonly","oldonly","use_piece","use_camera",
            "use_pieces_map","use_wrong","longer"]
    writes = index(table(HERE/"shared_write.csv"), "scene arm",[scenes,arms])
    panels = index(table(HERE/"shared_read.csv"),"scene arm")
    old = index(table(HERE/"contact_read.csv"),"scene arm")
    for s in scenes:
        check(panels,s,["compact","separate",*arms],old[s,"compact"])
        for key in ("valid","ok2","ok10","miss","sse","obj3_hit","obj7_hit"):
            assert panels[s,"separate"][key]==old[s,"separate"][key]
        for a in arms:
            r=writes[s,a]
            assert int(r["steps"])==(24 if a=="longer" else 8)
            assert 0<int(r["cameras"])<=int(r["groups"])
            assert all(0<=float(r["residual_"+u])<1. for u in ("1","2"))
        assert writes[s,"fixed"]["twist_2"] == "0.0"
    for (_,_,epoch),r in fit.items():
        assert int(r["step"])==20*int(epoch) and int(r["parameters"])==42611050
    print("checked",len(fit),"periods and",len(writes),"shared-solver fields")


def additional():
    ref = index(table(ROOT/"v7/fresh_scores.csv"), "scene arm")
    previous = index(table(ROOT/"v7/fresh_inputs.csv"), "scene")
    data = index(table(HERE/"additional_score.csv"), "scene arm")
    costs = index(table(HERE/"additional_write.csv"), "scene arm")
    assert (len(previous), len(data), len(costs)) == (6,42,24)
    for s, in previous:
        check(data,s,["compact","separate","go",*KINDS],ref[s,"compact"])
        for k in KINDS:
            assert costs[s,k]["writes"]==previous[s,]["writes"]
            assert costs[s,k]["planned"]==previous[s,]["planned"]
        for k in ("sse","ok10","ok2","close","miss","distant"):
            assert ref[s,"go"][k]==data[s,"go"][k]
    print("checked six additional sequences against original external maps")


def camera():
    prior={r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv") if r["arm"]=="compact"}
    modes=("natural","offset")
    methods=("raw","analytic","pose_only","map_only","reversed","shared","plain","pool","outer","wrong")
    costs=index(table(HERE/"pose_write.csv"),"scene mode arm",[prior.keys(),modes,methods])
    results=index(table(HERE/"pose_read.csv"),"scene arm")
    arms=[mode+"__"+a for mode,a in product(modes,methods)]
    for s in prior:
        check(results,s,["compact","separate",*arms],prior[s])
        for tag in modes:
            ref=costs[s,tag,"raw"]
            for k in methods:
                r=costs[s,tag,k]
                assert r["output_bytes"]==ref["output_bytes"] and r["active"]==r["live"]
                assert all(math.isfinite(float(x)) for key,x in r.items() if key not in ("arm","scene","mode"))
            if tag=="offset":
                assert abs(float(ref["translation_mm"])-20.)<.001 and abs(float(ref["rotation_mrad"])-10.)<.001
            assert costs[s,tag,"pose_only"]["translation_mm"]==costs[s,tag,"shared"]["translation_mm"]
    print("checked",len(costs),"pose traces and",len(results),"paired readouts")


def clearance():
    priors = {r["scene"]:r for r in table(ROOT/"v6/direct_pair.csv")if r["arm"]=="compact"and r["scene"].startswith("1_")}
    variants = ("base","move","clear","edge","guard","firm","hybrid","paint","tint")
    modes=("coarse","short","all","capped","detail")
    records=index(table(HERE/"clearance_cost.csv"),"scene method arm", [priors,modes,variants])
    panel=index(table(HERE/"clearance_score.csv"),"scene arm")
    starts={name:index(table(HERE/f"{name}_score.csv"),"scene arm") for name in ("budget","equity")}
    for s,base in priors.items():
        check(panel,s,["compact","separate",*(f"{m}__{k}"for m in modes for k in variants)],base)
        for m in modes:
            tag,rep=("budget","0")if m in modes[:3]else ("equity","2")
            ref=starts[tag][s,m+"_"+rep]
            assert len({records[s,m,k]["size"]for k in variants})==1
            assert panel[s,m+"__base"]["sse"]==ref["sse"]
            for a in ("base","paint"):
                assert all(panel[s,m+"__"+a][k]==ref[k]for k in
                           ("ok2","ok10","miss","close","distant","r3_hit","r7_hit"))
    print("checked",len(records),"native measurements and",len(panel),"readouts")


def light():
    sources=index(table(HERE/"clearance_score.csv"),"scene arm")
    modes=("all","capped","detail")
    labels=[f"{name}_{policy}{step}"for name in ("guard","edge","firm")
            for policy in ("unit","anchor")for step in (1,4)]
    maps=index(table(HERE/"light_score.csv"),"scene arm")
    scenes={s for s,_ in sources}
    visits=index(table(HERE/"light_cost.csv"),"scene method arm",[scenes,modes,labels])
    options=[f"{m}__{x}"for m in modes for x in labels]
    for s in scenes:
        check(maps,s,["compact","separate",*options],sources[s,"compact"])
        for opt in options:
            prior=sources[s,opt.rsplit("_",1)[0]]
            assert all(maps[s,opt][k]==prior[k] for k in
                       ("ok10","ok2","miss","distant","close","r3_hit","r7_hit","gained","harmed"))
    print("confirmed",len(visits),"paired optical updates")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit()
    exposure()
    rendered()
    boundary()
    plane()
    transfer()
    contact()
    color()
    shared()
    additional()
    camera()
    clearance()
    light()
