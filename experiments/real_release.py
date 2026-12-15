"""Cross-check two real captures and export image-free reference reports."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.verify import audit, check, load
from splatgain.real.metrics import aggregate_views


def pack(root, out, name):
    first, second = (load(root / f"report0{n}.json") for n in (1, 2))
    for field in ("config", "sequence_sha256", "query_hashes", "query_ids", "name", "device"):
        check(first[field] == second[field], "changed capture or query set")
    verify = audit(second, root / "views02")
    ev = second["events"]
    check(len(first["events"]) == len(ev), "count drift")
    probes = []
    summary_rows = []
    for i, (a, b) in enumerate(zip(first["events"], ev)):
        for key in ("before", "after", "action", "input_hash", "skip_hash"):
            check(a[key] == b[key], f"{key} drift")
        for branch, levels in a["scores"].items():
            check(levels == b["scores"][branch], f"branch {branch} changed at {i}")
        probe = load(root / "probes" / f"{i:05d}.json")
        check(probe["after"] == b["after"] and probe["event"] == i
              and probe["name"] == second["name"] and probe["tol"] == .1, "probe drift")
        r = b["scores"]["paired"]["10cm"]["regions"]["full"]
        check(probe["joint"]["transitions"] == r["transitions"], "probe vs all-group mismatch")
        check([p["local_id"] for p in probe["points"]] == list(range(b["n_extra"])), "missing ID")
        for p in probe["points"]:
            t = np.array(p["transitions"])
            check(t.sum() == r["valid_depth"] and p["net"] == p["gain"] - p["harm"]
                  and (t[:, 1].sum() - t[1, 1]) == p["gain"]
                  and (t[1].sum() - t[1, 1]) == p["harm"], "probe count mismatch")
        probes.append(probe)
        summary_rows.append(dict(scene=name, event=i, frame=b["frame_id"], base=b["n_base"],
                                 optional=b["n_extra"], active=b["points_after"],
                                 rays=r["valid_depth"], recovered=r["gain_count"],
                                 damaged=r["harm_count"], net=r["net_count"], net_pp=100*r["net"],
                                 delta_db=r["new"]["psnr_db"] - r["old"]["psnr_db"],
                                 sum_individual=probe["sum_marginals"]["net"],
                                 net_after_two=(b["scores"]["future"]["10cm"]["regions"]["full"]["net_count"]
                                                if "future" in b["scores"] else None)))
    placebo, cpu, gpu, one = [load(root/f"{k}.json")["events"][0]
                              for k in ["placebo04", "cpu04", "gpu04", "drop0_at04"]]
    for e in (placebo, cpu, gpu, one):
        check(e["index"] == 4 and e["after"] == ev[4]["after"], "spot check wrong event")
    check(placebo["skip_hash"] == placebo["after"], "placebo optimizer drift")
    check(gpu["scores"] == first["events"][4]["scores"], "event replay drift")
    delta = []
    for part in ("paired", "future", "insert"):
        for tol in ("5cm", "10cm"):
            for roi, p in placebo["scores"][part][tol]["regions"].items():
                check(not p["harm_count"] and not p["gain_count"] and p["old"] == p["new"],
                      "nonzero placebo")
                x, y = (e["scores"][part][tol]["regions"][roi] for e in (cpu, gpu))
                check(x["transitions"] == y["transitions"], "CPU/GPU mask mismatch")
                for side in ["old", "new"]:
                    if x[side]["psnr_db"] is not None:
                        delta.append(abs(x[side]["psnr_db"] - y[side]["psnr_db"]))
    check(one["scores"]["paired"]["10cm"]["regions"]["full"]["transitions"] ==
          probes[4]["points"][0]["transitions"], "single candidate branch mismatch")
    out.mkdir(exist_ok=True, parents=True)
    for suffix, data in [("report", second), ("probes", probes)]:
        dest = out / f"{name}_{suffix}.json.gz"
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        dest.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        check(load(dest) == data, "pack mismatch")
        verify[f"{suffix}_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    marginal = [pt["net"] for e in probes for pt in e["points"]]
    def signs(nums):
        return {k: sum(int(np.sign(z)) == i for z in nums)
                for k, i in [("positive", 1), ("zero", 0), ("negative", -1)]}
    verify.update(name=second["name"], exact_shared_scores=True, exact_recapture=True,
                  spot_event=4, max_cpu_gpu_delta_db=max(delta), placebo_exact=True,
                  leave_one_out_count=len(marginal), probe_signs=signs(marginal),
                  nonadditive=sum(x["joint"]["net"] != x["sum_marginals"]["net"] for x in probes),
                  mapping_ms=float(sum(e["map_ms"] for e in ev)),
                  map_p95_ms=float(np.percentile([e["map_ms"] for e in ev], 95)),
                  offline_s=second["offline_seconds"], full_10cm={})
    for branch in ("paired", "insert", "refine", "update", "future"):
        rows = [e["scores"][branch]["10cm"] for e in ev if e["n_extra"] and branch in e["scores"]]
        pooled = aggregate_views(rows)["regions"]["full"]
        verify["full_10cm"][branch] = dict(events=len(rows), signs=signs(
            [r["regions"]["full"]["net"] for r in rows]),
            rays=pooled["valid_depth"], gain=pooled["gain_count"], harm=pooled["harm_count"],
            net_pp=pooled["net"] * 100)
    return verify, summary_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/real"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    info, rows = {}, []
    for key in ("bonn", "vista"):
        info[key], summary = pack(args.root/key, args.output, key)
        rows.extend(summary)
        print(key, info[key]["probe_signs"], info[key]["nonadditive"])
    (args.output / "checks.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    with (args.output / "events.csv").open("w", newline="", encoding="utf8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
