"""Validate paired raw vs bounded projection readouts, then pack scalar tables."""
from argparse import ArgumentParser
from pathlib import Path

from experiments.v3_map_seed import SeedMap, aggregate, read, save


def collect(source, output, cases, benchmark=None):
    # Bounded measurements do not have a stored paired pixel-change baseline.
    # Keep comparable absolute counts, excluding self-relative zero values.
    drop = {"repairs2", "harms2", "made_near", "removed_near"}
    details, checks, costs, prefixes = [], [], [], []
    for name in cases:
        folder = source/name
        tags = ("D0_k0", "D4_k32", "D5_k32")
        variants = {tag: SeedMap.load(folder/f"{tag}.npz").fingerprint for tag in tags}
        for arm in (4, 5):
            tag = f"D{arm}_k32"
            r = next(r for r in read(folder/f"D{arm}_steps.csv") if r["step"] == "32")
            if r["input_sha"] != variants["D0_k0"] or r["output_sha"] != variants[tag]:
                raise ValueError("unsealed or changed map")
            costs.append(dict(case=name, **r))
        benchmark_name = "1_"+name if name.startswith("xyz_") else name
        control = benchmark/benchmark_name/"map.npz" if benchmark else None
        verified = bool(control and control.is_file())
        if verified and SeedMap.load(control).fingerprint != variants["D0_k0"]:
            raise ValueError("external D0 hash mismatch")
        frames = read(folder/"frames.csv")
        stats = read(folder/"leakage.csv")
        raw = {(r["index"], r["branch"]): r for r in read(folder/"joint.csv")}
        fixed = {(r["index"], r["branch"]): r for r in read(folder/"bounded.csv")}
        anchors = {int(r["anchor"]) for r in stats}
        if len(anchors) != 1 or raw.keys() != fixed.keys():
            raise ValueError("different query or reference set")
        prefixes.append(dict(case=name, anchor=next(iter(anchors)), scheduled=len(frames),
                             integrated=sum(int(r["integrated"]) for r in frames),
                             benchmark_match=int(verified), input_sha=variants["D0_k0"]))
        audited = {(r["index"], r["branch"]): r for r in stats}
        for key, row in raw.items():
            if row["status"] != fixed[key]["status"]:
                raise ValueError("changed frame status")
            if row["status"] == "ok":
                for k in ("points", "all_rays", "edge_rays", "channels"):
                    if row[k] != fixed[key][k]:
                        raise ValueError("changed denominator")
                if row["all_rays"] != audited[key]["valid"]:
                    raise ValueError("inconsistent depth coverage")
            for mode, rec in (("raw", row), ("bounded", fixed[key])):
                details.append(dict(case=name, renderer=mode, **rec))
        for rec in stats:
            checks.append(dict(case=name, **rec))
        print(name, len(raw), "verified", verified, flush=True)
    def absolute(rows):
        return [{k: v for k, v in row.items() if k not in drop} for row in rows]
    output.mkdir(parents=True, exist_ok=True)
    save(output/"scores.csv", absolute(details))
    save(output/"summary.csv", absolute(aggregate(details, ["case", "renderer", "branch"])))
    save(output/"checks.csv", checks)
    save(output/"prefixes.csv", prefixes)
    save(output/"steps.csv", costs)


def verify_matched(source, output, baseline, matched, full):
    """Validate the offline clock and every sampled view, plus the original run."""
    cases = (baseline, matched, full)
    if len(set(cases)) != 3:
        raise ValueError("expected three distinct cases")
    masks, steps = {}, {}
    for case in cases:
        folder = source/case
        masks[case] = read(folder/"frames.csv")
        variants = [read(folder/f"D{arm}_steps.csv") for arm in (4, 5)]
        if len(variants[0]) != 32 or len(variants[1]) != 32:
            raise ValueError("expected 32 steps")
        steps[case] = []
        for k, (x, y) in enumerate(zip(*variants, strict=True), 1):
            if int(x["step"]) != k or int(y["step"]) != k or x["selected"] != y["selected"]:
                raise ValueError("unpaired D4/D5 observations")
            steps[case].append(x["selected"])
    if steps[baseline] != steps[matched]:
        raise ValueError("different observation schedule")
    availability = []
    for records in zip(*masks.values(), strict=True):
        if len({r["index"] for r in records}) != 1 or records[0]["integrated"] != records[1]["integrated"]:
            raise ValueError("different scheduled inputs")
        availability.append(dict(index=records[0]["index"], **{
            k: v["integrated"] for k, v in zip(cases, records, strict=True)}))
    schedule = [dict(step=i+1, **{k: steps[k][i] for k in cases}) for i in range(32)]
    save(output/"availability.csv", availability)
    save(output/"schedule.csv", schedule)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--verify-matched", nargs=3, metavar=("BASE", "MASKED", "FULL"))
    p.add_argument("cases", nargs="+")
    a = p.parse_args()
    collect(a.source, a.output, a.cases, a.benchmark)
    if a.verify_matched:
        verify_matched(a.source, a.output, *a.verify_matched)
