"""Cross-check independent rolling replays and collect numeric ledgers."""
from argparse import ArgumentParser
from pathlib import Path

from experiments.v3_map_seed import aggregate, read, save


def report(source, output, cases, recovery=None):
    events, scores = [], []
    for case in cases:
        folder = source/"live"/case
        if case == "desk2_R5" and recovery:
            baseline = {r["index"]: r for r in read(recovery/"scores.csv") if r["clock"] == "final"}
        else:
            baseline = {r["index"]: r for r in read(source/case/"joint.csv") if r["branch"] == "D0_k0"}
        times = {}
        for r in read(folder/"events.csv"):
            i = int(r["index"])
            if i % 8 or (1+i) % 40 == 0:
                raise ValueError("incorrect write clock")
            times.setdefault(r["arm"], []).append((i, int(r["integrated"])))
            events.append(dict(case=case, **r))
        if len(times) != 4 or not all(t == times["L0"] for t in times.values()):
            raise ValueError("missing scheduled writes")
        snapshots = {}
        for r in read(folder/"live.csv"):
            branch, i = r["branch"], r["index"]
            snapshots.setdefault(branch, set()).add(i)
            if branch in ("L0_end", "L1_end"):
                for key in ("points", "all_ok2", "all_ok5", "all_ok10", "all_miss", "all_near"):
                    if r.get(key) != baseline[i].get(key):
                        raise ValueError("geometry changed outside the intended arm")
            scores.append(dict(case=case, **r))
        if len(snapshots) != 8 or any(keys != set(baseline) for keys in snapshots.values()):
            raise ValueError("missing views")
    output.mkdir(parents=True, exist_ok=True)
    save(output/"live_events.csv", events)
    save(output/"live_scores.csv", scores)
    save(output/"live_summary.csv", aggregate(scores, ["case", "branch"]))
    print(len(events), len(scores))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--recovery", type=Path, help="independent desk2 R5 benchmark folder")
    p.add_argument("cases", nargs="+")
    a = p.parse_args()
    report(a.source, a.output, a.cases, a.recovery)
