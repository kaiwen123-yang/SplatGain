"""Compute paired, continuously rolled, and resource results from frozen records."""
import json
import csv
from pathlib import Path
import argparse
from math import isclose
import numpy as np

BASE = Path(__file__).resolve().parents[1]/"results/b3"
SCENES = ("bonn","vista","vista_new","vista_b3")
MODELS = ("b3_risk","top36_fill","b3_raw")  # raw timing added after inspecting quality
CONTROLS = ("b1","tiled_b1")
MEASURES = ("wall_s","cpu_s","p95_ms","peak_rss_kib")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def quality_records(data):
    require(set(data)==set(SCENES),"Missing scene")
    rows, contrasts = [], []
    for s, arms in data.items():
        b1=arms["b1"]
        require(arms["tiled_b1"]["final"]==b1["final"],"Fast baseline drift")
        for name, r in arms.items():
            require(r["committed"][-1]["after"]==r["final"],"Final state mismatch")
            require(len(r["committed"])==len(b1["committed"]),"Missing mapping frame")
            for j,e in enumerate(r["committed"]):
                kept = e["kept"]
                require(e["event"]==j and len(kept)==len(set(kept))<=48,"Invalid selection")
                if name.startswith("b3_") and e["pool"]==48:
                    require(kept[:24]==list(range(24)) and sum(i<48 for i in kept)==36,"Changed budget")
            for tol in ("10","5"):
                all_views = np.array(r["per_view"][tol])
                whole = r["end"][tol]["full"]
                require(np.array_equal(all_views.sum(0),whole["transitions"]),"Bad view aggregation")
                require(np.array_equal(all_views.sum(2),np.array(b1["per_view"][tol]).sum(2)),
                        "Unpaired reference margins")
                for roi,x in r["end"][tol].items():
                    if not x["valid_depth"]:
                        continue
                    t=np.array(x["transitions"])
                    delta=t.sum(0)-t.sum(1)
                    require(x["net_count"]==delta[1]==x["gain_count"]-x["harm_count"],"Net mismatch")
                    require(x["valid_depth"]==t.sum()==b1["end"][tol][roi]["valid_depth"],"Support mismatch")
                    require(int(t[:,1].sum())==x["new"]["correct"],"Bad correct count")
                    before,after=x["old"],x["new"]
                    rows.append(dict(scene=s,method=name,region=roi,tolerance_cm=int(tol),
                                     queries=len(all_views),points=r["points"],rays=x["valid_depth"],
                                     recovered=x["gain_count"],damaged=x["harm_count"],
                                     net=int(delta[1]),near_delta=int(delta[0]),
                                     far_delta=int(delta[2]),miss_delta=int(delta[3]),
                                     correct_pct=100*after["correct_rate"],delta_pp=100*x["net"],
                                     penalized_pp=100*(delta[1]-.5*delta[0])/x["valid_depth"],
                                     psnr_db=after["psnr_db"],delta_psnr_db=after["psnr_db"]-before["psnr_db"],
                                     ssim=after["ssim"],delta_ssim=after["ssim"]-before["ssim"]))
            require(isclose(100*r["end"]["10"]["full"]["net"],
                            r["view_diagnostics"]["pooled"]["correct_pp"],abs_tol=1e-10),
                    "View weighting mismatch")
        for new,old in [("b3_pooled","b3_raw"),("b3_views","b3_pooled"),
                        ("b3_grouped","b3_views"),("b3_risk","b3_grouped"),
                        ("b3_risk","b3_unary"),("b3_risk","top36_fill"),
                        ("b3_risk","route_interaction_fill"),("b3_risk","b1")]:
            diff,changed=[],0
            for a,b in zip(arms[new]["frozen"],arms[old]["frozen"],strict=True):
                require(a["event"]==b["event"] and a["valid"]==b["valid"],"Different snapshots")
                diff.append(a["net"]-b["net"])
                changed+=int(set(a["kept"])!=set(b["kept"]))
            x=np.array(diff)
            contrasts.append(dict(scene=s,method=new,control=old,events=len(x),
                                  changed=changed,wins=int((x>0).sum()),ties=int((x==0).sum()),
                                  losses=int((x<0).sum()),frozen_net=int(x.sum()),
                                  rolled_net=arms[new]["end"]["10"]["full"]["net_count"]-
                                             arms[old]["end"]["10"]["full"]["net_count"]))
    return rows,contrasts


def resources(folder,data):
    result=[]
    seen={}
    for method in MODELS:
        for control in CONTROLS:
            d=read(folder/f"{method}_vs_{control}.json")
            require(set(d["scenes"])==set(SCENES) and d["baseline"]==control
                    and d["variant"]==method, "Wrong comparison")
            for s,t in d["scenes"].items():
                require(t["order_counts"]=={"AB":3,"BA":3} and len(t["pairs"])==6,"Unbalanced order")
                for j,pair in enumerate(t["pairs"]):
                    require(pair["order"]==("AB","BA")[j%2],"Wrong ordering")
                    for side,name in (("A",control),("B",method)):
                        row=pair[side]
                        ref=data[s][name]
                        require(row["variant"]==name and row["points"]==ref["points"]
                                and row["final_sha256"]==ref["final"],"Different timed map")
                        require(row["stream"]==(name!="b1"),"Decoder mismatch")
                        signature=(row["input_sha256"],row["sequence_sha256"],row["query_ids"],row["map_ids"])
                        require(seen.setdefault(s,signature)==signature,"Input drift")
                ok=True
                for k in MEASURES:
                    m=t["metrics"][k]
                    ratios=[p["B"][k]/p["A"][k] for p in t["pairs"]]
                    np.testing.assert_allclose(m["ratios"],ratios,atol=1e-12)
                    require(isclose(m["ratio_geomean"],np.exp(np.mean(np.log(ratios))),abs_tol=1e-12)
                            and isclose(m["u95_median_sign"],max(ratios),abs_tol=1e-12),"Wrong ratio")
                    passed=max(m["u95_geomean_t"],m["u95_median_sign"])<=1
                    ok=ok and passed
                    result.append(dict(scene=s,method=method,control=control,metric=k,
                                       control_mean=m["a_mean"],method_mean=m["b_mean"],
                                       ratio=m["ratio_geomean"],upper_mean=m["u95_geomean_t"],
                                       upper_median=m["u95_median_sign"],passed=passed,
                                       all_passed=t["all_four_nonincrease"]))
                require(ok==t["all_four_nonincrease"],"Gate mismatch")
    return result


def collect(folder=BASE):
    data=read(folder/"quality.json")
    rows, contrasts = quality_records(data)
    return {"quality":rows,"contrasts":contrasts,"resources":resources(folder,data)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=BASE)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=collect(args.folder)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,rows in report.items():
        with (args.out/f"{name}.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows))
