"""Check that quality and runtime are from identical maps, then export audit tables."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"results/b2"
SCENES = ("bonn", "vista", "vista_new")
COSTS = ("cost", "shared", "cost_fill", "cost_rule", "cost_route",
         "cost_rule_stream", "route_shared", "rule_shared")
MEASURES = ("wall_s", "cpu_s", "p95_ms", "peak_rss_kib")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def collect():
    quality = {k: {} for k in SCENES}
    for stem in ("quality", "extension", "route", "holdout"):
        for scene, arms in json.loads((BASE/(stem+".json")).read_text(encoding="utf8")).items():
            require(not set(arms).intersection(quality[scene]), "Duplicated quality record")
            quality[scene].update(arms)
    scores, runs = [], []
    for scene, arms in quality.items():
        base = arms["b1"]
        for variant, result in arms.items():
            if variant in ("b1","tiled_b1","fast_b1"):
                require(result["final"] == base["final"], "Fast B1 changed the actual map")
            require(result["committed"][-1]["after"] == result["final"], "Final state mismatch")
            require(len(result["committed"]) == len(base["committed"]), "Frame count mismatch")
            for event in result["committed"]:
                ids = event["kept"]
                require(len(ids) == len(set(ids)) and len(ids) <= 48, "Bad capacity")
            for tol, masks in result["end"].items():
                for region, x in masks.items():
                    if not x["valid_depth"]:
                        continue
                    require(x["old"] == base["end"][tol][region]["old"] or
                            all(x["old"][k] == base["end"][tol][region]["old"][k] for k in
                                ("correct", "misses", "psnr_db","ssim","mae_m")), "Changed reference")
                    count = x["new"]["correct"] - x["old"]["correct"]
                    require(x["net_count"] == count == x["gain_count"] - x["harm_count"],
                            "Inconsistent transition")
                    require(x["valid_depth"] == base["end"][tol][region]["valid_depth"], "Support changed")
                    scores.append(dict(scene=scene, variant=variant, cm=int(tol), region=region,
                        points=result["points"], rays=x["valid_depth"], recovered=x["gain_count"],
                        damaged=x["harm_count"], net=count, coverage_percent=100*x["new"]["correct_rate"],
                        delta_pp=100*x["net"], psnr=x["new"]["psnr_db"],
                        delta_db=x["new"]["psnr_db"]-x["old"]["psnr_db"],
                        ssim=x["new"]["ssim"], delta_ssim=x["new"]["ssim"]-x["old"]["ssim"],
                        miss_delta=x["new"]["misses"]-x["old"]["misses"],
                        far_delta_pp=100*(x["new"]["far_rate"]-x["old"]["far_rate"]),
                        common_mae_delta_cm=100*(x["new"]["common_mae_m"]-x["old"]["common_mae_m"]),
                        frozen_full10_net=result["frozen_summary"]["net"]))
    seen = {}
    for stem in COSTS:
        record = json.loads((BASE/(stem+".json")).read_text(encoding="utf8"))
        for scene, result in record["scenes"].items():
            require(len(result["pairs"]) == 6 and result["order_counts"] == {"AB":3,"BA":3},
                    "Missing timing pairs")
            for pair in result["pairs"]:
                for side in ("A","B"):
                    worker = pair[side]
                    k = worker["variant"]
                    require(worker["final_sha256"] == quality[scene][k]["final"], "Timed map drift")
                    require(worker["points"] == quality[scene][k]["points"], "Changed point count")
                    token = (worker["input_sha256"],worker["sequence_sha256"],worker["query_ids"])
                    require(token == seen.setdefault(scene, token), "Scene or decoded inputs changed")
            for key in MEASURES:
                m = result["metrics"][key]
                require(m["nonincrease_both"] == (max(m["u95_geomean_t"],m["u95_median_sign"]) <= 1),
                        "Resource gate mismatch")
                runs.append(dict(audit=stem, scene=scene, metric=key, baseline=record["baseline"],
                    variant=record["variant"], stream=record.get("stream","none"),
                    baseline_mean=m["a_mean"], variant_mean=m["b_mean"], ratio=m["ratio_geomean"],
                    mean_upper=m["u95_geomean_t"], median_upper=m["u95_median_sign"],
                    passed=m["nonincrease_both"], all_four=result["all_four_nonincrease"]))
    return scores,runs


if __name__=="__main__":
    for rows, filename in zip(collect(), ("quality.csv","resources.csv")):
        with (BASE/filename).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(filename,len(rows))
