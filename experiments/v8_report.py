"""Build the offline review from the same aggregates as the numerical checks."""
from statistics import mean,median
from experiments.v9_psnr import pooled_psnr
import hashlib
import json
import argparse

from experiments.v8_check import HERE, table
from experiments.v8_cost_check import load as process_data
from experiments.v8_examples_check import verify as verify_examples


SCANS = ("vista","vista_new","vista_b3","office")
INTERNAL = ("cubicle_frame","kitchen_mantis","office_ship","outdoor_mouse")
ROOT = HERE.parents[1]
DRAFT = ROOT/"docs/study/v8"
STANDARD = ("ok10_pct", "ok2_pct", "close_pct", "distant_pct", "miss_pct", "psnr", "ssim", "lpips")
TESTS = ("budget","equity","complete","flow","deployment","validation")
ACTORS = (("go","coarse","short","all"), ("go","selected","capped","detail"),
          ("go","joint","guard","unit"),("go","joint","unit","untouched"),
          ("go","odds","outer","none"),("go","odds"))


def read(name):
    return table(HERE/(name+".csv"))


def costs(tag, arms):
    reps=tuple(map(str,range(8 if tag=="validation"else 4)))
    clocks, data, rows = process_data(tag,arms,reps)
    lines = []
    for r in rows:
        t = next(v for v in rows if v["arm"]=="go" and v["rep"]==r["rep"])
        valid = not any(y[k] for y in (t,r)for k in ("foreign","unknown"))
        c=clocks["1_desk",r["arm"],r["rep"]].get("group_usage_usec")
        other=None if not c else (float(c)/1.e6-r["cpu_s"])/r["process_s"]
        lines.append(dict(**r, quiet=valid, speed=t["process_s"]/r["process_s"],other=other))
    return lines


def summarize(rows, quiet=True):
    out = []
    for arm in dict.fromkeys(v["arm"]for v in rows):
        group = [v for v in rows if v["arm"]==arm and (v["quiet"] or not quiet)]
        ref = [v for v in rows if v["arm"]=="go" and v["rep"] in [t["rep"] for t in group]]
        wall = median(v["process_s"]for v in group)
        out.append(dict(arm=arm,n=len(group), seconds=wall, speed=median(v["process_s"]for v in ref)/wall,
                        peak=max(v["peak_mib"] for v in group), bytes=median(v["field_bytes"]for v in group),
                        values=[mean(v[k]for v in group) for k in STANDARD]))
    return out


def corridor():
    out = []
    for camera in ("x1","previous"):
        for source,label,k,names in (("horizon_quality","base","method",["small_pose"]),
                        ("horizon_quality","local","method",["local","local_pose","small","small_pose"]),
                        ("polish_quality","after","initial",["joint_11","pool_11","plain_11","outer_11"])):
            rows=read(source)
            for variant in names:
                chosen = [v for v in rows if v["camera"]==camera and v[k]==variant]
                arms = ("map","separate") if label=="base" else (("start_mix_rgb",) if label=="after" else ()) + tuple(
                    f"n{j}_mix_rgb"for j in (24,96,288,768,2304))
                for arm in arms:
                    picked = [v for v in chosen if v["arm"]==arm]
                    assert {q["fold"]for q in picked}=={"1","2","3"} and len(picked)==3
                    def s(key):
                        return sum(int(q[key]) for q in picked)
                    values = [100*s(field)/s("valid") for field in ("ok10","ok2","close","distant","miss")]
                    values.append(pooled_psnr(s("channels"),s("sse")))
                    name = arm if label=="base" else variant
                    position = arm.split("_")[0]
                    out.append(dict(camera=camera, key=name, step=int(position[1:]) if position.startswith("n") else 0,
                             gains=s("gain"), harms=s("harm"), scores=values, correct=s("ok10"),
                             folds=[100*int(v["ok10"])/int(v["valid"]) for v in sorted(picked,key=lambda x:x["fold"])]))
    return out


def counts(label, rows):
    assert len({v["scene"]for v in rows})==len(rows)>0
    def s(k):return sum(int(v[k])for v in rows)
    return dict(key=label, values=[mean(float(v[k])for v in rows)for k in STANDARD],
                n3=s("obj3_n"), h3=s("obj3_hit"), n7=s("obj7_n"), h7=s("obj7_hit"),
                gain=s("gained"), harm=s("harmed"))


def objects():
    tables = {"old":read("plane_map"),"internal":read("support_read"),
              "contact":read("contact_read"),"color":read("color_read"),"shared":read("shared_read")}
    options = [("old","compact"),("old","color_near"),("old","range24_near"),("old","outline24_near"),
               ("contact","joint_11"),("color","joint_11__plain4"),("color","joint_11__anchor4"),
               ("color","pool_11__plain4"),("color","outer_11__plain4"),("color","unprotected_11__plain4"),
               ("shared","shared_11"),("shared","longer")]
    out = {}
    for cohort,scenes in (("old",SCANS),("internal",INTERNAL)):
        out[cohort] = {}
        for sub in ("all",*scenes):
            rows = []
            for sheet,key in options:
                t = tables[cohort if sheet=="old" else sheet]
                picked = [q for q in t if q["arm"]==key and q["scene"]in scenes and (sub=="all" or sub==q["scene"])]
                assert len(picked)==(4 if sub=="all" else 1)
                rows.append(counts(key, picked))
            out[cohort][sub] = rows
    return out


def attribution():
    a = []
    for v in read("sensitivity"):
        if v["metric"] in ("ok10_pct","ok2_pct","close_pct","psnr"):
            a.append({k:(x if k in ("stage","opponent","metric") else float(x))
                      for k,x in v.items()if k not in ("least_without","most_without")})
    return a


def protected():
    from experiments.v8_residual_check import audit,SEEDS,label,revisit,domain
    data,_,_,scenes=audit()
    methods=("odds","separate","prior_joint","plain","outer","pool","pool_native","joint",
             "quadratic","unprotected","compact")
    public=sorted((s for s in scenes if domain(s)!="corridor"),key=lambda s:(domain(s),s))
    def line(s,m):
        rows=[data[s,label(m,n)]if s else revisit(data,label(m,n))for n in SEEDS]
        return [round(mean(float(x[k])for x in rows),9)for k in STANDARD]
    sets={s:{m:line(s,m)for m in methods}for s in public}
    return dict(scenes=sets,domains={s:domain(s)for s in public},revisit={m:line(None,m)for m in methods})


def prospective():
    """Show the signed result first. Diagnostic cameras are deliberately separate."""
    from experiments.v8_transfer_check import SITES
    from experiments.v8_depth_check import MODES
    rows={(r["scene"],r["camera"],r["arm"]):r for r in read("transfer_read")}
    depth={(r["scene"],r["method"],r["arm"]):r for r in read("prospective_depth")}
    trajectories={r["scene"]:r for r in read("transfer_pose")}
    info={r["scene"]:r for r in read("prospective_query")}
    out=[]
    for s in SITES:
        def metrics(c,m,a):
            row=rows[s,c,a]
            x=[float(row[k])for k in STANDARD]
            if c=="first":
                v=depth[s,m,a]
                for j,k in enumerate(STANDARD[:5]):
                    x[j]=100*int(v[k[:-4]])/int(v["valid"])
            return x
        def record(c,m):
            return [metrics(c,m,a)for a in ("go","odds_11")]
        out.append(dict(scene=s,**{k:int(info[s][k])for k in ("planned","writes","complete","queries","lost")},
                        **{k:float(trajectories[s][k])for k in ("first_rms_m","rigid_rms_m","relative_rms_m")},
                        depth={m:record("first",m)for m in MODES},
                        poses={c:record(c,"expected")for c in ("rigid","previous","writing")}))
    return out


def collect():
    examples = verify_examples()
    clocks={name:costs(name,tags)for name,tags in zip(TESTS,ACTORS,strict=True)}
    modes=[dict(group=v["group"],method=v["method"],**{k:float(x) for k,x in v.items()
            if k not in ("group","method")}) for v in read("depth_summary")]
    def numbers(rows,keys):
        return [{k:(v if k in keys else round(float(v),9) if v else None) for k,v in r.items()}for r in rows]
    spatial=numbers(read("surface_summary"),("group","method","mm","arm"))
    exchange=numbers([r for r in read("exchange_effect") if r["source"]=="raw" and r["target"]=="joint"],
                     ("group","condition","source","target","metric"))
    factor=numbers(read("factor_summary"),("group","condition","model"))
    assert (len(spatial),len(exchange),len(factor))==(68,80,220)
    # Keep historical series separate from later operations on the same scenes.
    def select(name,columns):
        pick=set(columns.split())
        raw=read(name)
        assert pick<=set(raw[0])
        return numbers([{k:v for k,v in r.items()if k in pick}for r in raw],
             ("group","arm","width","reader","method","spacing","model","target","seed","scene","mm","condition","stage"))
    latest=dict(
        clocks=select("color_summary","group target arm pairs seconds speed over10 mib host_mib bytes gpu_j all_pass ok10_pct ok2_pct close_pct miss_pct distant_pct psnr ssim lpips"),
        figures=select("color_surface_summary","group arm mm method precision5 recall5 f5 f2 recall2 far_front_per_k"),
        playback=select("read_summary","target arm group pairs after_init_ms repeat_median_ms repeat_p95_ms"),
        grid=select("grid_summary","group width reader spacing model points bytes ok10 ok2 close miss r3_pct r7_pct psnr ssim lpips"),
        real=select("real_grid_summary","group width reader arm segments mean_bytes mean_points ok10 ok2 close miss r3 r7 psnr ssim lpips"),
        limit=select("layer_summary","group width arm reader ok10 ok2 close miss r3 r7 either2 either10 r3_centre r3_all3 r3_possible r7_possible"),
        light=select("unranged_summary","group width arm psnr known_psnr ssim lpips"),
        edits=select("support_field_summary","group width reader arm ok10 ok2 close miss r3 r7 psnr ssim lpips area"),
        models=select("contrast_summary","group arm seed ok10_pct ok2_pct close_pct miss_pct r3 r7 psnr ssim lpips"),
        attention=select("attention_summary","group stage rows avg_tv output_rel switched_pct"),
        again=select("reflow_summary","group condition model ok10_pct ok2_pct close_pct miss_pct sparse10 sparse2 psnr ssim lpips"))
    latest["effects"]=numbers(read("contrast_effect"),("group","reference","metric"))
    latest["contact"]=numbers(read("address_contact"),("group","subset"))
    latest["second"]=numbers(read("context_summary"),("group","target","arm"))
    latest["times"]=numbers(read("context_pairs"),("arm","rep"))
    latest["tangent"]=select("context_structure","scene arm group r3 r7 ok10_pct ok2_pct close_pct miss_pct psnr ssim lpips")
    assert len(latest["contact"])==9 and len(latest["times"])==48
    def recent(name,keys):
        return numbers(table(HERE.parent/"v9"/(name+".csv")),keys.split())
    latest["paired"]=numbers(read("prefetch_summary"),("group","target","arm"))
    latest["ratios"]=numbers(read("prefetch_pairs"),("arm","rep"))
    latest["reobserved"]=recent("surface_summary","group scene arm method mm")
    latest["profile"]=recent("motion_summary","group arm width reader method")
    latest["poses"]=recent("motion_error","method clock")
    latest["sections"]=recent("partition_summary","group reader method")
    latest["counts"]=recent("partition_changes","group other")
    latest["room"]=recent("office_summary","width sensor arm reader")
    latest["roomPass"]=recent("office_decisions","path width reader sensor")
    latest["officeLayers"]=recent("office_layers","reader group method")
    latest["nearBias"]=recent("movie_bias","sensor arm path")
    latest["clip"]=recent("shared_clip_summary","target group site arm reader")
    latest["isolated"]=recent("clip_summary","target group site arm reader")
    latest["joint"]=recent("joint_summary","phase method scope")
    assert len(latest["isolated"])==80 and len(latest["joint"])==20
    latest["series"]=recent("series_summary","arm reader group")
    latest["omit"]=[v for v in recent("recording_sensitivity",
        "phase arm reference group omit measure failed") if v["phase"]=="v9" and v["group"]=="complete"]
    assert len(latest["series"])==24 and len(latest["omit"])==110
    latest["clock9"]=recent("clock_summary","group target arm")
    latest["deltas9"]=recent("clock_profiles","group arm scene")
    assert len(latest["clock9"])==36 and len(latest["deltas9"])==48
    latest["order"]=recent("order_summary","group arm source")
    latest["trim"]=recent("trim_summary","group policy foreground")
    latest["plates"]=recent("movie_panels","path position sensor file sha256")
    assert all(hashlib.sha256((HERE.parent/"v9"/"frames"/v["file"]).read_bytes()).hexdigest()==v["sha256"]
               for v in latest["plates"])
    assert len(latest["plates"])==8 and len(latest["roomPass"])==32
    assert len(latest["profile"])==288 and len(latest["sections"])==170 and len(latest["reobserved"])==80
    return dict(latest=latest,spatial=spatial,exchange=exchange,factor=factor,
                depth=modes,transfer=prospective(),protected=protected(),timing=clocks,
                panels={name:summarize(rows)for name,rows in clocks.items()},
                allpanels={name:summarize(rows,False)for name,rows in clocks.items()},
                actors=attribution(),corridor=corridor(),objects=objects(),
                cases=[{k:(x if k in ("label","scene") else int(x)) for k,x in r.items() if k!="sha256"}
                       for r in read("examples")],views=[100*(int(v["fixed"])-int(v["broken"]))/int(v["valid"])for v in examples])


def build(check):
    obj=collect()
    data=json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    template=(DRAFT/"review.template.html").read_text(encoding="utf8")
    assert template.count("%%EVIDENCE%%")==1
    payload=template.replace("%%EVIDENCE%%",data.replace("</","<\\/")).encode()
    file=HERE/"index.html"
    if check:
        assert file.read_bytes()==payload
    else:
        file.write_bytes(payload)
    print("review",len(payload),hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    if not __debug__:
        raise RuntimeError("enable assertions")
    build(parser.parse_args().check)
