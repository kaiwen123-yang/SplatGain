"""Pack frozen experiment ledgers. Check query support and snapshot identities."""
from argparse import ArgumentParser
from pathlib import Path

from experiments.v3_map_seed import aggregate, read, save


def collect(source, destination, cases):
    rows, costs, seen = [], [], {}
    for case in cases:
        folder = source/case
        prefix = None
        traces = {}
        requests = {}
        for arm_file in sorted(folder.glob("D*_steps.csv")):
            trial = read(arm_file)
            for event in trial:
                if prefix is None:
                    prefix = event["input_sha"]
                if prefix != event["input_sha"]:
                    raise ValueError(f"mixed initial maps for {case}")
                indices = event["selected"]
                if any(int(i) % 8 or (int(i)+1) % 40 == 0 for i in indices.split()):
                    raise ValueError("unexpected observation")
                if requests.setdefault(event["step"], indices) != indices:
                    raise ValueError("unpaired camera selection")
                if event["output_sha"]:
                    branch = event["arm"]+"_k"+event["step"]
                    if branch in traces:
                        raise ValueError("repeated branch")
                    traces[branch] = event
                    costs.append(dict(case=case, branch=branch, **event))
        if not prefix:
            raise ValueError(f"missing solver ledger for {case}")
        if not (folder/"joint.csv").exists():
            raise ValueError(f"missing J2/J3/J4 readout for {case}")
        supports = {}
        for stem in ("joint", "fit15", "fit67", "edits"):
            scores = folder/(stem+".csv")
            if not scores.exists():
                continue
            for record in read(scores):
                i, branch = record["index"], record["branch"]
                key = case, i, branch
                if key in seen:
                    if seen[key] != record:
                        raise ValueError(f"unreproducible repeated readout {key}")
                    continue
                if (int(i)+1) % 40:
                    raise ValueError("not a held-out view")
                baseline = seen.get((case, i, "D0_k0"), record)
                if branch != "D0_k0" and branch not in traces:
                    raise ValueError(f"no matching optimiser output {key}")
                if baseline["status"] != record["status"]:
                    raise ValueError("unpaired reference availability")
                if record["status"] == "ok":
                    if (int(record["repairs2"])-int(record["harms2"]) !=
                            int(record["all_ok2"])-int(baseline["all_ok2"])):
                        raise ValueError("incorrect repair counts")
                    if (int(record["made_near"])-int(record["removed_near"]) !=
                            int(record["all_near"])-int(baseline["all_near"])):
                        raise ValueError("incorrect near counts")
                    if (int(record["all_rays"]) != int(baseline["all_rays"]) or
                            int(record["edge_rays"]) != int(baseline["edge_rays"])):
                        raise ValueError("unpaired depth support")
                    if branch != "D0_k0":
                        cost = traces[branch]
                        delta = sum(int(cost[k]) for k in ("split", "born"))
                        delta -= sum(int(cost[k]) for k in ("merged", "pruned"))
                        if int(record["points"]) != int(baseline["points"])+delta:
                            raise ValueError("inconsistent topology")
                rows.append(dict(case=case, **record))
                seen[key] = record
                supports.setdefault(branch, set()).add(i)
        if not all(x == supports["D0_k0"] for x in supports.values()):
            raise ValueError("missing queries")
    destination.mkdir(parents=True, exist_ok=True)
    save(destination/"refit_scores.csv", rows)
    save(destination/"refit_summary.csv", aggregate(rows, ["case", "branch"]))
    save(destination/"refit_steps.csv", costs)
    print(len(cases), "cases", len(rows), "readouts", len(costs), "checkpoints")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("cases", nargs="+")
    args = p.parse_args()
    collect(args.source, args.output, args.cases)
