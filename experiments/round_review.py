"""Independent arithmetic checks for the December research cut.

This file uses the Python standard library only. No mapper, evaluation code, model or
network is imported. Run after the scientific workers and receipt writers have exited.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from io import StringIO
from math import fsum, isclose, isfinite, log10
from pathlib import Path
from statistics import median
from zipfile import ZipFile
import gzip
import json
import re

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
MAIN = ("1_desk","1_desk2","1_xyz","1_room")
QUERIES = dict(zip(MAIN,[14,15,19,33]))
OLD = ("cables_3","camera_shake_1","planar_2","large_loop_1")
MORE = ("plant_3","mannequin_7","kidnap_1","einstein_1","desk_changing_1")
SCENE = set(MAIN+OLD+MORE)
SCORE = ("ok2_pct","ok10_pct","mae_cm","miss_pct","edge10_pct","psnr","ssim","lpips")
SEEDS = ("11","29","47")


def require(x,reason):
    if not x:
        raise ValueError(reason)


def digest(p):
    h = sha256()
    with p.open("rb") as f:
        while b:=f.read(1048576):
            h.update(b)
    return h.hexdigest()


def csv(data):
    f = DictReader(StringIO(data.decode("utf-8-sig")))
    require(len(set(f.fieldnames))==len(f.fieldnames),"duplicate column")
    result = list(f)
    require(result and all(None not in r and None not in r.values() for r in result),"malformed table")
    return result


def rows(file):
    return csv((RESULTS/(file+".csv")).read_bytes())


def one(records,**values):
    found = [r for r in records if all(r[k]==str(v) for k,v in values.items())]
    require(len(found)==1,("missing or repeated",values,len(found)))
    return found[0]


def mean(a):
    a = list(a)
    require(len(a)>0,"empty average")
    return fsum(a)/len(a)


def avg(group,k):
    return mean(float(q[k]) for q in group if q[k]!="")


def total(group,k):
    values = [float(r[k]) for r in group]
    require(all(x.is_integer() for x in values),('fractional count',k))
    return sum(map(int,values))


def same(observed,reported,label,abs_tol=2.e-8):
    if observed is None:
        require(reported in ("",None),(label,reported,"undefined"))
        return
    require(isclose(float(observed),float(reported),rel_tol=1.e-10,abs_tol=abs_tol),
            (label,"reconstructed",observed,"recorded",reported))


def compare(group,reported,keys,label):
    for k in keys:
        values = [float(r[k]) for r in group if r[k] not in ("",None)]
        same(mean(values) if values else None,reported[k],(label,k))


def fingerprint(a):
    return sha256(a).hexdigest()


def recompute(data,scene):
    """Disjoint count partitions first, pooled sensor metrics second."""
    q = csv(data)
    tum = scene in MAIN
    indices = [int(r["index"]) for r in q]
    require(indices==sorted(set(indices)),("duplicate frame",scene))
    require(all(i%(40 if tum else 8)==(39 if tum else 4) for i in indices),("query contamination",scene))
    if tum:
        require(len(indices)==QUERIES[scene],("missing camera",scene))
    for r in q:
        require(all(isfinite(float(v)) for v in r.values()),"nonfinite table")
        count = lambda key:int(r[key])
        n = count("valid")
        hit = count("hit")
        require(n==hit+count("miss")==count("near")+count("middle")+count("far"),"support mismatch")
        require(hit==count("close")+count("distant")+count("ok10"),"10 cm partition")
        for field in ("hit","ok10"):
            require(sum(count(b+"_"+field) for b in ("near","middle","far"))==count(field),"depth bands")
        require(0<=count("edge2")<=count("edge5")<=count("edge10")<=count("edge")<=n,"edge nesting")
        require(0<=count("ok2")<=count("ok5")<=count("ok10")<=count("ok20")<=count("ok50")
                <=count("ok100")<=hit<=n,"threshold nesting")
        pixels = 640*480 if tum else 739*458
        require(count("channels")==3*pixels and 0<=n<=pixels,"wrong raster")
        require(0<=count("sse")<=65025*3*pixels,"RGB SSE")
        require(-1.000001<=float(r["ssim"])<=1.000001 and float(r["lpips"])>=-1.e-7,"appearance bounds")
    def ratio(k,den="valid"):
        div = total(q,den)
        return 100.*fsum(float(r[k]) for r in q)/div if div else None
    result = {k+"_pct":ratio(k) for k in ("ok2","ok5","ok10","ok20","ok50","ok100","close","distant","miss")}
    for k in ("edge2","edge5","edge10"):
        result[k+"_pct"] = ratio(k,"edge")
    result.update(views=len(q),valid=total(q,"valid"),hits=total(q,"hit"),mae_cm=ratio("abs_m","hit"),
            capped_cm=ratio("capped_m"),severe_hit_pct=ratio("severe","hit"),
            psnr=10.*log10(total(q,"channels")*65025./total(q,"sse")),ssim=avg(q,"ssim"),lpips=avg(q,"lpips"))
    return result,tuple((int(r["index"]),int(r["valid"]),int(r["edge"])) for r in q)


class PerView:
    """Read either a verified public delta with earlier tables, or the original computation tree."""
    def __init__(self,root,archive,priors):
        self.root = root
        self.data = {}
        self.by_name = {}
        self.coverage = {}
        self.checked = set()
        self.units = Counter()
        self.count = 0
        self.paths = set()
        if archive:
            with ZipFile(archive) as z:
                names = set(z.namelist())
                require(len(names)==len(z.namelist()) and z.testzip() is None,"archive members")
                for line in z.read("SHA256SUMS").decode("ascii").splitlines():
                    sha,p = line.split("  ",1)
                    require(sha==fingerprint(z.read(p)),("archive digest",p))
                for r in csv(z.read("index.csv")):
                    path = r["logical"]
                    require(path not in self.by_name,"duplicate logical record")
                    self.by_name[path] = r
                    if r["source"].startswith("tables/"):
                        raw = z.read(r["source"])
                        require(r["source"]=="tables/"+fingerprint(raw)+".csv","bad address")
                        self.data[r["sha256"]] = raw
            missing = {r["sha256"] for r in self.by_name.values()}-set(self.data)
            for f in priors:
                with ZipFile(f) as z:
                    for n in z.namelist():
                        if not missing:
                            break
                        if n.endswith(".csv"):
                            raw = z.read(n)
                            key = fingerprint(raw)
                            if key in missing:
                                self.data[key] = raw
                                missing.discard(key)
            require(not missing or root is not None,("prior tables needed",len(missing)))

    def verify(self,path,r=None):
        p = Path(path)
        require(not p.is_absolute() and ".." not in p.parts,"unsafe path")
        names = SCENE.intersection(p.parts)
        require(len(names)==1,("unknown or mixed source",path))
        s = next(iter(names))
        b = self.by_name.get(path)
        if b and b["sha256"] in self.data:
            data = self.data[b["sha256"]]
        else:
            require(self.root is not None,("unavailable view file",path))
            data = (self.root/p).read_bytes()
        sha = fingerprint(data)
        result,mask = recompute(data,s)
        if b:
            require(sha==b["sha256"] and len(data)==int(b["bytes"]) and result["views"]==int(b["rows"]),
                    ("index mismatch",path))
            if self.root is not None:
                require((self.root/p).read_bytes()==data,("archived bytes differ",path))
        require(mask==self.coverage.setdefault(s,mask),("population drift",path))
        if r is not None:
            for k,value in result.items():
                if k in r:
                    same(value,r[k],(path,k))
            for k in ("readout","views_sha","table"):
                if k in r:
                    require(r[k]==sha,(path,"hash",k))
            self.checked.add(path)
        if path not in self.paths:
            self.paths.add(path)
            self.units[p.parts[0]] += 1
            self.count += len(mask)
        return result

    def finished(self):
        require(set(self.by_name)<=self.checked,("unmatched index",sorted(set(self.by_name)-self.checked)[:8]))
        return dict(files=len(self.paths),views=self.count,sections=dict(self.units),
                    index_entries=len(self.by_name),distinct_views={k:len(v) for k,v in self.coverage.items()})


def regroup(summary,detail,keys,measures=SCORE):
    keyed = defaultdict(list)
    for r in detail:
        keyed[tuple(r[k] for k in keys)].append(r)
    seen = set()
    for r in summary:
        label = tuple(r[k] for k in keys)
        require(label not in seen and label in keyed,("unexpected group",label))
        seen.add(label)
        compare(keyed[label],r,measures,label)
    require(seen==set(keyed),("omitted group",set(keyed)-seen))


def clocks(view):
    output = {}
    for directory,base,stem in (("bench/spacing","v3z/clock_spacing","v3z/clock_spacing"),
                                ("native/timed","v3ab/timed","v3ab/clock_timed"),
                                ("native/repeated","v3ab/repeated","v3ab/clock_repeated")):
        raw,expanded,summary = rows(base),rows(stem+"_per_field"),rows(stem+"_summary")
        require(len(raw)==len(expanded)==84 and sorted(int(x["order"]) for x in raw)==list(range(84)),base)
        require(len({r["arm"] for r in raw})==7,"arm count")
        for s in MAIN:
            group = [q for q in raw if q["scene"]==s]
            require(len(group)==21 and all(len({r[k] for r in group})==1 for k in ("writes","sensor","track")),s)
        for r in raw:
            s,a,j = r["scene"],r["arm"],r["round"]
            h = one(expanded,scene=s,arm=a,round=j)
            require(all(r[k]==h[k] for k in r),("clock joined to different run",s,j,a))
            p = f"{directory}/r{j}/{s}/{a}"
            if view:
                if a!="fusion":
                    view.verify(p+("/per_view.csv" if a=="go" else "/views.csv"),h)
                elif view.root:
                    view.verify(f"smooth/scores/{s}/fusion_0/per_view.csv",h)
                if view.root:
                    src = view.root/p
                    if (src/"clock.json").exists():
                        c = json.loads((src/"clock.json").read_bytes())
                        require(all(str(c[k])==r[k] for k in ("scene","arm","round","map_id","track","sensor")),"time record")
                        same(c["process_s"],r["process_s"],"process time")
                    if a!="fusion":
                        path = next((src/"goRun/gs/merged").glob("*/point_cloud.ply")) if a=="go" else src/"field.sg16"
                        require(path.stat().st_size==int(r["output_bytes"]) and digest(path)==r["map_id"],("sealed map",p))
        times = {}
        shared = 0
        for final in summary:
            a = final["arm"]
            group = [q for q in expanded if q["arm"]==a]
            require(len(group)==12 and total([x for x in group if x["round"]=="0"],"writes")==399,a)
            compare(group,final,SCORE,a)
            for k in ("process_s","prepared_s","points","output_bytes"):
                block = []
                for s in MAIN:
                    part = [float(x[k]) for x in group if x["scene"]==s]
                    require(len(part)==3,(s,k))
                    block.append(sorted(part)[1])
                number = fsum(block) if k.endswith("_s") else mean(block)
                same(number,final[k],(stem,a,k))
                if k=="process_s":
                    times[a] = number
            n = sum(int(x["other_contexts"])>0 for x in group)
            same(n,final["colocated"],"sampled concurrency")
            shared += n
        if not directory.startswith("native"):
            output["spacing"] = dict(process_ratio=times["go"]/times["once4"],shared=shared)
            continue
        label = directory.split("/")[-1]
        a,b = times["native4once"],times["go"]
        sensitivity = one(rows("v3ab/clock_sensitivity"),batch=label)
        room = (b-10.*a)/9.
        same(room,sensitivity["allowed_shared_s"],"serial budget")
        same(b/a,sensitivity["ratio"],"clock ratio")
        low = fsum(min(float(x["process_s"]) for x in raw if x["scene"]==s and x["arm"]=="go") for s in MAIN)
        high = fsum(max(float(x["process_s"]) for x in raw if x["scene"]==s and x["arm"]=="native4once") for s in MAIN)
        same(low/high,sensitivity["worst_observed_combination"],"observed extremes")
        rounds = []
        for j in range(3):
            e = [r for r in raw if r["round"]==str(j) and r["arm"] in ("native4once","go")]
            ratio = fsum(float(z["process_s"]) for z in e if z["arm"]=="go")/fsum(float(z["process_s"]) for z in e if z["arm"]=="native4once")
            q = one(rows("v3ab/clock_rounds"),batch=label,rep=j)
            same(ratio,q["ratio"],"one round")
            rounds.append(dict(ratio=ratio,shared=sum(int(v["other_contexts"])>0 for v in e)))
        output[label] = dict(primary_s=a,go_s=b,ratio=b/a,versus_python=times["python4once"]/a,
                    maximum_serial_s=room,shared=shared,observed_extremes=low/high,rounds=rounds)
    for h in rows("v3ab/parity_passA"):
        if view:
            view.verify(f"native/passA/{h['scene']}/{h['label']}/views.csv",h)
    eps = dict(delta_ok10_pct=.1,delta_mae_cm=.1,delta_psnr=.1,delta_ssim=.005,delta_lpips=.005)
    for batch in ("timed","repeated"):
        parity = rows(f"v3ab/{batch}_quality")
        require(len(parity)==60 and all(abs(float(x[k]))<=v for k,v in eps.items() for x in parity),"parity tolerances")
        p = rows(f"v3ab/{batch}_poses")
        require(len(p)==12 and total(p,"rows")==1197 and all(max(float(x["max_m"]),float(x["max_rad"]))<1.e-6 for x in p),
                "integration alignment")
    return output


def sequence(view):
    paths = [("v3z/continuous","continuous"),("v3z/drift/continuous_analytic","attribution")]
    for key,source in paths:
        q = rows(key)
        regroup(rows(key+"_summary"),q,("arm","color"))
        if view:
            for r in q:
                view.verify(f"events/{source}/{r['scene']}/{r['arm']}_{r['seed']}/{r['color']}/views.csv",r)
    for key,branch in (("v3z/guard","bounded"),("v3z/paired_guard/guard_analytic","guard_pair")):
        q = rows(key)
        regroup(rows(key+"_summary"),q,("arm",))
        if view:
            for r in q:
                label = r["arm"]+("_"+r["seed"] if r["seed"]!="0" else "")
                view.verify(f"events/{branch}/{r['scene']}/{label}/views.csv",r)
    if view:
        for r in rows("v3z/detail"):
            view.verify(f"events/spatial/{r['mode']}/scores/{r['scene']}/{r['arm']}/views.csv",r)
    crossed = rows("v3z/paired_guard/guard_analytic")
    changes = {s:float(one(crossed,scene=s,arm="on_on")["ok10_pct"])-float(one(crossed,scene=s,arm="off_off")["ok10_pct"]) for s in MAIN}
    for key in ("v3z/factorial","v3z/controlled"):
        grouped = rows(key+"_scene")
        headline = [v for v in rows(key) if v["case"]!="all_six"]
        regroup(headline,grouped,("arm","case","view"),("ok10_pct","ok2_pct","mae_cm","miss_pct","edge10_pct"))
    contrasts = {}
    for mode in ("fixed","follow"):
        group = [v for v in rows("v3z/controlled_tests") if v["view"]==mode]
        for v in group:
            ok = float(v["delta_pp"])>0 and int(v["pos_scenes"])>=3 and int(v["pos_seeds"])==3
            ok &= float(v["edge_pp"])>=0 and float(v["miss_pp"])<=0
            require(int(v["passes"])==int(ok),("control test",mode,v["ref"]))
        contrasts[mode] = total(group,"passes")
    return dict(guard_change=changes,controlled_pass=contrasts)


def training_ledger():
    report = {}
    for name,family,trace,loss,hashkey in (("v3v","arm","trace","loss","weights"),
            ("v3w","kind","trace","cost","filesha"),("v3y","kind","trace","cost","filesha"),
            ("v3z","family","trace","objective","weights"),("v3aa","kind","curve","loss","model")):
        records = rows(name+"/models")
        steps = 0
        labels = set()
        for r in records:
            label = r[family]+"_"+r["seed"]
            require(label not in labels and r["seed"] in SEEDS,"duplicate or unknown fit")
            labels.add(label)
            raw = gzip.decompress((RESULTS/name/"curves"/(label+".csv.gz")).read_bytes())
            require(fingerprint(raw)==r[trace],("trace digest",name,label))
            seq = csv(raw)
            expected = int(r["steps"])
            require([int(x["step"]) for x in seq]==list(range(1,expected+1)),("missing optimizer step",label))
            for entry in seq:
                require(isfinite(float(entry[loss])) and isfinite(float(entry["grad"])),("nonfinite training",name,label))
                require(entry.get("scene") not in MAIN,"development stream counted as training")
            steps+=len(seq)
        require({p.name[:-7] for p in (RESULTS/name/"curves").glob("*.csv.gz")}==labels,"unmatched curve")
        report[name] = dict(fits=len(labels),updates=steps,unique_weight_files=len({q[hashkey] for q in records}))
    return report


def learned(view):
    models = rows("v3aa/models")
    require(len(models)==15 and total(models,"steps")==6480,"training total")
    for seed in SEEDS:
        items = [x for x in models if x["seed"]==seed]
        require(len(items)==5 and all(len({r[k] for r in items})==1 for k in ("initial","parameters","code","schedule")),
                "unequal training input")
    for r in models:
        label = r["kind"]+"_"+r["seed"]
        raw = gzip.decompress((RESULTS/"v3aa/curves"/(label+".csv.gz")).read_bytes())
        require(fingerprint(raw)==r["curve"],("curve",label))
        entries = csv(raw)
        require([int(x["step"]) for x in entries]==list(range(1,433)),label)
        require(not set(q["scene"] for q in entries).intersection(MAIN),"evaluation sequence in fitting stream")
        require(all(isfinite(float(x["loss"])) and isfinite(float(x["grad"])) for x in entries),label)
    sources = rows("v3aa/training_streams")
    require(len(sources)==90 and all((q["epoch"]=="1" or q["kind"]=="fixed")==(q["behavior"]=="sensor")
            for q in sources),"behavior policy")
    for scene in {x["scene"] for x in sources}:
        block = [r for r in sources if r["scene"]==scene]
        require(len({v["field"] for v in block if v["epoch"]=="1"})==1,"inconsistent initial teacher maps")
    fields = rows("v3aa/maps")
    scored = rows("v3aa/scores")
    require(len(fields)==len(scored)==140 and total(fields,"updates")==13825,"persistent writes")
    for h in fields:
        item = {k:h[k] for k in ("scene","arm","seed")}
        q = one(scored,**item)
        require(int(h["bytes"])==16*int(h["points"])+72 and int(h["violations"])==0,"invalid persistent map")
        name = "persistent/maps/{scene}/{arm}_{seed}".format(**item)
        if view:
            view.verify(name+"/views.csv",q)
            if view.root:
                for p,key in (("field.sg16","map"),("events.csv","trace"),("poses.npy","applied")):
                    require(digest(view.root/name/p)==h[key],(name,p))
    results = rows("v3aa/summary")
    regroup(results,scored,("arm",))
    comparisons = rows("v3aa/paired")
    outcomes = []
    ar = one(results,arm="signed")
    for r in comparisons:
        name = r["ref"]
        ref = one(results,arm=name)
        gaps = {}
        for s in MAIN:
            for k in SEEDS:
                a = one(scored,scene=s,seed=k,arm="signed")
                b = one(scored,scene=s,seed="0" if name in ("direct","sensor") else k,arm=name)
                gaps[s,k] = float(a["ok10_pct"])-float(b["ok10_pct"])
        wins = sum(v>0 for v in gaps.values())
        n = sum(mean(gaps[s,k] for k in SEEDS)>0 for s in MAIN)
        seeds = sum(mean(gaps[s,k] for s in MAIN)>0 for k in SEEDS)
        for key,value in dict(wins=wins,pos_scenes=n,pos_seeds=seeds,delta_pp=mean(gaps.values())).items():
            same(value,r[key],(name,key))
        passes = mean(gaps.values())>0. and n>=3 and seeds==3 and float(ar["edge10_pct"])>=float(ref["edge10_pct"]) and float(ar["miss_pct"])<=float(ref["miss_pct"])
        require(int(passes)==int(r["passes"]),"wrong decision rule")
        if int(r["required"]):
            outcomes.append(dict(ref=name,delta_pp=mean(gaps.values()),wins=wins,passes=passes))
    require(len(outcomes)==7,"primary comparator set")
    raw = rows("v3aa/matched_views")
    index = defaultdict(dict)
    for x in raw:
        key = (x["scene"],x["seed"],x["index"])
        require(x["arm"] not in index[key],"repeated action")
        index[key][x["arm"]] = x
    require(len(index)==243 and len(raw)==2916,"matched count")
    alt = list(next(iter(index.values())))
    exact = {"any":alt,"learned":["signed","plain","pool","external","fixed"],
             "bias":["signed","blank","shift","inverse"],"switch":["signed","sensor","direct","sequential"]}
    headroom = {}
    for field,options in exact.items():
        blocks = defaultdict(Counter)
        for (s,k,i),d in index.items():
            require(set(d)==set(alt) and all(len({q[t] for q in d.values()})==1 for t in ("old","valid","write","edge")),"different prefix")
            before = int(d["signed"]["ok10"])
            for q in d.values():
                require(int(q["signed_gain"])-int(q["signed_harm"])==before-int(q["ok10"]),"paired pixel contrast")
            best = max(int(d[t]["ok10"]) for t in options)
            blocks[s,k].update(valid=int(d["signed"]["valid"]),gain=best-before)
        headroom[field] = mean(100.*v["gain"]/v["valid"] for v in blocks.values())
        same(headroom[field],one(rows("v3aa/choices_summary"),choices=field)["best_pp"],field)
    masked = [x for x in raw if x["arm"]=="blank"]
    return dict(fits=len(models),training_steps=total(models,"steps"),fields=len(fields),matched=len(raw),
                required=outcomes,passes=sum(q["passes"] for q in outcomes),whole_action_ceiling=headroom,
                blank_changed=total(masked,"changed_tiles"),blank_gain=total(masked,"signed_gain"),blank_harm=total(masked,"signed_harm"))


def field_data():
    reduced = rows("v3aa/relocalization")
    require(total(reduced,"held")==1158 and total(reduced,"missing")==6,"field queries")
    report = {}
    for file in ("v3aa/view_quality","v3aa/denser/view_quality"):
        r = rows(file)
        for z in (x for x in r if x["fold"]=="0"):
            sel = [y for y in r if y["arm"]==z["arm"] and y["pose"]==z["pose"] and y["fold"]!="0"]
            require(len(sel)==3 and total(sel,"valid")==182225898 and total(sel,"views")==1158,"field denominator")
            require(all(int(a["corrected"])-int(a["damaged"])==int(a["net"]) for a in sel),"direction")
            for key in ("valid","views","net","changed","corrected","damaged","hits"):
                same(total(sel,key),z[key],"fold additivity")
            correct = sum(round(float(q["ok10_pct"])*int(float(q["valid"]))/100.) for q in sel)
            same(100.*correct/total(sel,"valid"),z["ok10_pct"],"pooled depth")
            same(fsum(float(q["mae_cm"])*int(float(q["hits"])) for q in sel)/total(sel,"hits"),z["mae_cm"],"pooled hit MAE")
            report[file+"/"+z["arm"]+"/"+z["pose"]] = dict(rate=float(z["ok10_pct"]),net=int(z["net"]))
    for q in rows("v3z/ridge_private"):
        if q["scene"]!="all":
            continue
        parts = [p for p in rows("v3z/ridge_private_counts") if p["arm"]==q["arm"]]
        require(len(parts)==3,"thin structure folds")
        for src,den,dst in (("ok10","valid","ok10_pct"),("r3_ok10","r3_ridge","r3_ok10_pct"),
                            ("r3_side_false","r3_side","r3_side_false_pct")):
            same(100.*total(parts,src)/total(parts,den),q[dst],("proxy",src))
    return report


def historical(view):
    out = {}
    # The original analytic map is repeated for three pairing seeds. Use a single physical copy.
    start = rows("v3v/regions")
    data = [q for q in start if q["split"]=="dev" and q["arm"]=="ddd"]
    require(len(data)==12,"missing historical calibration")
    unique = []
    for scene in MAIN:
        sel = [r for r in data if r["scene"]==scene]
        require(len(sel)==3 and all(len({q[k] for q in sel})==1 for k in SCORE),"nonidentical paired baseline")
        x = one(sel,seed="11")
        unique.append(x)
        if view and view.root:
            reference = one(rows("v3v/anchors"),scene=scene)
            saved = csv((view.root/f"run/scores/{scene}/anchor_0/summary.csv").read_bytes())[0]
            require(saved["track"]==reference["track"] and saved["map_sha"]==reference["map_sha"],"original history")
            view.verify(f"run/scores/{scene}/anchor_0/per_view.csv",x)
    compare(unique,one(rows("v3v/macros"),arm="ddd",split="dev"),SCORE,"initial poses")
    out["original"] = avg(unique,"ok10_pct")
    for file,local in (("control","aligned"),("smooth_control","smooth")):
        stats = rows("v3v/"+file+"_tum")
        x = [q for q in stats if q["split"]=="dev" and q["arm"]=="anchor"]
        require(total(x,"writes")==399 and total(x,"views")==81,"earlier mapping clock")
        avg_row = one(rows("v3v/"+file+"_macro"),arm="anchor",split="dev")
        compare(x,avg_row,SCORE,file)
        out[file] = avg(x,"ok10_pct")
        if view and view.root:
            for q in x:
                folder = f"{local}/scores/{q['scene']}/anchor_0"
                r = csv((view.root/folder/"summary.csv").read_bytes())[0]
                require(r["track"]==q["track"] and r["map_sha"]==q["map_sha"],"camera or output mismatch")
                view.verify(f"{folder}/per_view.csv",q)
    return out


def edits(view):
    changes = {}
    for file,kind,n in (("v3ac/opacity","rebut/tum",24),("v3ac/exchange/opacity","rebut/exchange/tum",84),
                         ("v3ae/scores","source/analytic",40)):
        counts = rows(file)
        sname = "v3ae/summary" if file.startswith("v3ae/") else file+"_summary"
        mac = rows(sname)
        require(len(counts)==n,file)
        regroup(mac,counts,("arm",),(*SCORE,"r3_ok10_pct","r3_side_false_pct"))
        for r in counts:
            s,a = r["scene"],r["arm"]
            ref = one(counts,scene=s,arm="base")
            require(r["valid"]==ref["valid"] and r["points"]==ref["points"],("edit denominator",file,s,a))
            correct = lambda q:round(float(q["ok10_pct"])*int(q["valid"])*.01)
            require(correct(r)-correct(ref)==int(r["net"])==int(r["gained"])-int(r["harmed"]),"repair count")
            if view:
                view.verify(f"{kind}/{s}/{a}/views.csv",r)
        for h in mac:
            group = [r for r in counts if r["arm"]==h["arm"]]
            require(len(group)==4 and total(group,"net")==int(h["net"]),"net reconciliation")
        if file=="v3ac/opacity":
            xy = [one(mac,arm=x) for x in ("ball","matched")]
            require(xy[0]["selected"]==xy[1]["selected"]=="452","unequal edits")
            changes["equal_count_net_delta"] = int(xy[0]["net"])-int(xy[1]["net"])
        if file.startswith("v3ae/"):
            control = one(mac,arm="sequential")
            test = one(mac,arm="joint")
            changes["joint_minus_sequential_pp"] = float(test["ok10_pct"])-float(control["ok10_pct"])
            changes["joint_minus_base_net"] = int(test["net"])
            model = rows("v3ae/models")
            require(total([r for r in model if r["arm"]=="joint"],"writes")==399,"masked writes")
            for s in MAIN:
                group = [r for r in model if r["scene"]==s]
                require(len(group)==10 and all(len({q[x] for q in group})==1 for x in
                     ("slots_sha","base_sha","points","bytes","sensor","track")),"optical proposal drift")
                if view and view.root:
                    for r in group:
                        d = view.root/kind/s/r["arm"]
                        require(digest(d/"field.sg16")==r["map_id"] and digest(d/"applied.npy")==r["poses"],"optical bytes")
    movement = rows("v3ac/exchange/receipts")
    for r in movement:
        if r["arm"].endswith(("_return","_general")) and "narrow" not in r["arm"]:
            require(r["source_capacity_used"]==r["received_units"] and int(r["alpha_change"])==0,"alpha leakage")
    changes["balanced_transfer_units"] = total([x for x in movement if x["arm"]=="pose_return"],"received_units")
    return changes


def cameras(view):
    panel = rows("v3ad/panel")
    report = {}
    for k in ("orb8","orb_dense","sift8","orb4","orb2"):
        gp = rows("v3ad/"+k+"_chain")
        runs = rows("v3ad/"+k+"_scores")
        ext = rows("v3ad/"+k+"_integrations")
        require(total(gp,"writes")==total(gp,"scheduled")==418 and total(ext,"rows")==418,k)
        require(len(gp)==4 and len(runs)==8 and all(int(x["accepted"]) and int(x["clock_exact"]) for x in ext),"missing calibration")
        for x in gp:
            same(float(x["front_process_s"])+float(x["mapper_process_s"]),x["total_process_s"],"serial time")
            require(x["writes"]==one(ext,scene=x["scene"])["rows"],"unpaired external")
        for a in ("ours","go"):
            g = [q for q in runs if q["arm"]==a]
            label = one(panel,method=a,variant=k)
            require(total(g,"views")==81 and total(g,"writes")==418,"different input")
            compare(g,label,SCORE,k)
            if a=="ours":
                same(fsum(float(q["total_process_s"]) for q in gp),label["chain_s"],"elapsed")
                report[k] = dict(correct10=avg(g,"ok10_pct"),chain_s=float(label["chain_s"]))
            if view:
                for q in g:
                    h = one(gp,scene=q["scene"])
                    require(h["track"]==q["track"] and h["sensor"]==q["sensor"],"different sensor")
                    suffix = "views.csv" if a=="ours" else "goRun/per_view.csv"
                    view.verify(f"faster/{k}/external/{q['scene']}/{suffix}",q)
    dense = [q for s in MAIN for q in rows("v3ad/polish/"+s)]
    require(len(dense)==64,"missing geometry variant")
    regroup(rows("v3ad/polish/summary"),dense,("variant",))
    if view:
        for q in dense:
            view.verify(f"faster/{q['variant']}/external/{q['scene']}/views.csv",q)
    return report


def external(view):
    h = rows("v3ad/control/attempts")
    scores = rows("v3ad/control/scores")
    accepted = [q for q in h if int(q["accepted"])]
    require(len(h)==38 and len(accepted)==len(scores),"external attempt count")
    for q in accepted:
        z = one(scores,scene=q["scene"],variant=q["variant"])
        require(q["writes"]==q["returns"] and q["points"]==z["points"] and int(q["status"])==0,"wrong integrator")
        require(float(q["max_m"])<1.e-6 and float(q["max_rad"])<1.e-6,"pose mismatch")
        if view:
            s,k = q["scene"],q["variant"]
            file = "known/scores/plant_3/go/views.csv" if s=="plant_3" else f"external/{s}/per_view.csv"
            view.verify(f"gopanel/{k}/{file}",z)
    macro = rows("v3ad/control/summary")
    subset = [q for q in scores if q["scene"] in MAIN]
    regroup(macro,subset,("variant",))
    world = rows("v3ad/control/world")
    views = rows("v3ad/control/sensors")
    for record in views:
        group = [r for r in world if r["variant"]==record["variant"] and r["scene"]==record["scene"]]
        offset = 0
        for p in sorted(group,key=lambda x:int(x["merged_start"])):
            require(int(p["merged_start"])==offset and p["over_10um"]=="0","unexplained spatial merge")
            offset += int(p["points"])
        require(offset==int(record["points"]),"unaccounted submap points")
    keep = one(macro,variant="retain")
    base = one(rows("v3ab/clock_repeated_summary"),arm="native4once")
    return dict(attempts=len(h),accepted=len(accepted),views=total(scores,"views"),
          integrator_cameras=total(accepted,"writes"),submaps=len(world),centers=total(world,"points"),
          training_views=total(views,"writes"),native_minus_retained={k:float(base[k])-float(keep[k]) for k in SCORE})


def transfers(view,extra):
    # Each source here is one measured track. Subset aliases never count as new maps.
    summary = {}
    for prefix,folder,names in (("eth/","eth/",OLD),("eth/additional/","eth/additional/",MORE if extra else ())):
        if not names:
            continue
        groups = []
        attempted = []
        for s in names:
            tracks = rows(prefix+s+"_tracks")
            for mode in ("known","sensor"):
                t = one(tracks,mode=mode)
                entries = rows(prefix+s+"_"+mode+"_quality")
                external = rows(prefix+s+"_"+mode+"_attempts")
                attempted += external
                require(sum(q["arm"]=="go" for q in entries)==int(external[-1]["accepted"]),"missing failed comparator")
                require(len({x["queries"] for x in entries})==1,"query identity")
                for q in entries:
                    require(q["sensor"]==t["sensor"] and q["track"]==t["track"] and q["written"]==t["written"],"changed camera")
                    require(int(q["views"])+int(q["missing_ref"])==int(t["queries"]),"lost ETH queries")
                    if view:
                        view.verify(f"{folder}{mode}/scores/{s}/{q['arm']}/views.csv",q)
                groups.extend(entries)
        if prefix=="eth/":
            for q in rows("eth/summary"):
                g = [x for x in groups if x["scene"]==q["scene"] and x["mode"]==q["mode"] and x["arm"].split("_")[0]==q["arm"]]
                require(len(g)==int(q["seeds"]),"missing transfer model")
                compare(g,q,SCORE,"eth")
        else:
            claimed = rows("eth/additional/scores")
            require(len(claimed)==len(groups),"missing transfer result")
            for q in claimed:
                raw = one(groups,scene=q["scene"],mode=q["mode"],arm=q["arm"])
                require(all(q[k]==raw[k] for k in SCORE),"transfer score changed")
            for r in rows("eth/additional/summary"):
                good = {q["scene"] for q in claimed if q["arm"]=="go" and q["mode"]==r["mode"]}
                sel = [v for v in groups if v["arm"]==r["arm"] and v["mode"]==r["mode"] and (r["group"]=="all" or v["scene"] in good)]
                require(len(sel)==int(r["scenes"]),"paired-only support")
                compare(sel,r,SCORE,"extra mean")
        summary[prefix] = dict(maps=len(groups),views=total(groups,"views"),attempts=len(attempted),
                 rejected=sum(1-int(r["accepted"]) for r in attempted))
    for section,arms in (("recovery",("sparse","adjusted","overlap_old","overlap_new")),
                         ("reverse",("extended","relaxed","common"))):
        result = rows(f"eth/{section}/comparison")
        records = []
        for s in ("camera_shake_1","large_loop_1"):
            for k in arms:
                if s=="large_loop_1" and k=="overlap_old":
                    require(one(result,scene=s,lane=k,arm="direct")["reused"]=="1","reused map")
                    continue
                content = rows(f"eth/{section}/{k}/{s}_sensor_quality")
                for q in content:
                    if view:
                        view.verify(f"eth/{k}/sensor/scores/{s}/{q['arm']}/views.csv",q)
                records.extend(content)
                for row in (r for r in result if r["lane"]==k and r["scene"]==s):
                    compare([f for f in content if f["arm"].split("_")[0]==row["arm"]],row,SCORE,(s,k))
            a,b = ("overlap_old","overlap_new") if section=="recovery" else ("adjusted","common")
            x,y = [one(result,arm="direct",scene=s,lane=k) for k in (a,b)]
            require(x["sensor"]==y["sensor"] and x["valid"]==y["valid"],"different intersection")
        summary[section] = dict(maps=len(records),views=total(records,"views"))
    return summary


def sensitivity(view):
    answers = {}
    for stage,a,b in (("v3aa","signed","plain"),("v3aa","signed","sensor"),
                      ("v3ae","joint","sequential"),("v3ae","joint","base")):
        data = rows(stage+"/scores")
        delta = {}
        for s in MAIN:
            def m(arm):
                return avg([r for r in data if r["arm"]==arm and r["scene"]==s],"ok10_pct")
            delta[s] = m(a)-m(b)
        leave = {s:mean(v for k,v in delta.items() if k!=s) for s in MAIN}
        answers[stage+"_"+a+"_minus_"+b] = dict(scenes=delta,without=leave)
    values = {}
    for arm in ("base","joint","sequential","more"):
        batch = [r for r in rows("v3ae/models") if r["arm"]==arm]
        slots,active = total(batch,"slots"),total(batch,"nonzero_new")
        out = dict(proposed=slots,nonzero=active,percentage=100.*active/slots)
        if view and view.root:
            encoded = 0
            for q in batch:
                payload = (view.root/"source"/"analytic"/q["scene"]/arm/"field.sg16").read_bytes()
                require(payload[:8]==b"SGAX16V1" and sha256(payload[:-32]).digest()==payload[-32:],"invalid SG16")
                n = int.from_bytes(payload[8:16],"little")
                require(n==int(q["points"]) and len(payload)==72+n*16,"wrong output size")
                # SG16 starts at byte 40 and the opacity byte is 12 bytes into each slot.
                reserve = payload[52:-32:16][int(q["old"]):]
                require(len(reserve)==int(q["slots"]) and sum(x>0 for x in reserve)==int(q["nonzero_new"]),
                        "nonzero optical support changed in encoding")
                encoded += sum(reserve)
            out["stored_average_peak"] = encoded/(slots*255.)
        values[arm] = out
    answers["admission"] = values
    return answers


def audit(inputs=None,archive=None,priors=()):
    require((ROOT/"results/eth/additional/summary.csv").is_file(),"Wait for the complete registered panel")
    view = PerView(inputs,archive,priors) if inputs or archive else None
    result = dict(training=training_ledger(),historical=historical(view),sequence=sequence(view),learned=learned(view),
                  sensitivity=sensitivity(view),
                  cameras=cameras(view),external=external(view),edits=edits(view),
                  timings=clocks(view),field=field_data(),transfer=transfers(view,True))
    if view:
        result["per_view"] = view.finished()
    return result


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--live",type=Path,help="authorized experiment root. Read only.")
    parser.add_argument("--archive",type=Path,help="checked public numerical delta")
    parser.add_argument("--prior",type=Path,action="append",default=[],help="supply any older table archives without extraction")
    parser.add_argument("--save",type=Path,help="a new JSON file for the machine-readable receipt")
    opts = parser.parse_args()
    result = audit(opts.live,opts.archive,opts.prior)
    answer = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if opts.save:
        with opts.save.open("x",encoding="utf8",newline="\n") as f:
            f.write(answer)
    print(answer,end="")
