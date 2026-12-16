"""S9 offline reanalysis of S8 receipts. Uses no images, weights or training.

A unit is a natural (room, step, frozen) prefix. The three seeds share it.
Every d_* is relative to the original system on the same next query after
reassociation. Oracle metrics use the query solely to measure the attainable
10 cm count for a *fixed* menu, never to make a deployable decision.
oracle2 = best of standard / analytic, oracle3 also allows keep (neither
birth group in the window). Extra scores measure positive marginal value
over that per-prefix oracle, separately per model and seed. Label masses
use all 8 conditions, never pooled with the natural quality observations.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOMS = ("bonn", "vista", "vista_new", "vista_b3", "meeting")
SEEDS = (11, 29, 47)
MODELS = ("mlp", "plain", "signed")
CONTROLS = ("standard", "keep", "analytic")
ARMS = [(m, 0) for m in CONTROLS] + [(m, s) for m in MODELS for s in SEEDS]
SUPPORT = ("room", "step", "case", "query", "all_rays", "obj_rays", "edge_rays")
METRICS = ("all_ok10", "all_ok5", "all_ok2", "all_near", "all_miss", "edge_ok10", "obj_ok10")


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def unique(rows, key):
    data = {}
    for row in rows:
        k = key(row)
        if k in data:
            raise ValueError(f"duplicate entry {k}")
        data[k] = row
    return data


def check_folds(source):
    stats = json.loads((source/"full_fits.json").read_text(encoding="utf8"))["stats"]
    fits = unique(stats, lambda r: (r["held"], r["mode"], r["seed"]))
    if set(fits) != {(r, m, s) for r in ROOMS for m in MODELS for s in SEEDS}:
        raise ValueError("missing fold, model or seed")
    for r in stats:
        if sorted(r["train"]) != sorted(set(ROOMS) - {r["held"]}):
            raise ValueError("held room in training or omitted training room")


def load_grid(source):
    labels = unique(read(source/"struct_labels.csv"), lambda r: r["frozen"])
    grid = unique((r for room in ROOMS for r in read(source/f"grid_{room}.csv")),
                  lambda r: r["frozen"])
    if len(labels) != 240 or set(grid) != {k for k, v in labels.items() if int(v["future"])}:
        raise ValueError("missing or invented successor")
    mass = [[0.]*4 for _ in range(8)]
    for stamp, r in grid.items():
        if any(r[k] != labels[stamp][k] for k in ("room", "step", "case")):
            raise ValueError("different grid intervention")
        scores = [int(r[f"score{i}"]) for i in range(4)]
        winners = [i for i, x in enumerate(scores) if x == max(scores)]
        if len(winners) == 4 or sum(1 << i for i in winners) != int(r["full"]):
            raise ValueError("unexpected abstention or wrong full-grid vote")
        for i in winners:
            mass[int(r["case"])][i] += 1/len(winners)
    if any(abs(sum(row) - 27) > 1.e-8 for row in mass):
        raise ValueError("unequal case support")
    votes = [dict(case=i, artificial_deletion=int(bool(i & 4)), windows=27,
                  **{f"mass{j}": v for j, v in enumerate(row)}) for i, row in enumerate(mass)]
    return labels, grid, votes


def load_natural(source, labels):
    def key(r):
        return r["frozen"], r["mode"], int(r["seed"])

    def natural(table):
        return (r for r in table if r["case"] == "0" and r["mode"] in CONTROLS + MODELS)

    bridge = (r for room in ROOMS for r in read(source/f"bridge_{room}.csv")
              if r["mode"] in CONTROLS)
    archived = unique(natural(bridge), key)
    learned = unique(natural(read(source/"full.csv")), key)
    if archived.keys() & learned.keys():
        raise ValueError("control duplicated in the learned table")
    archived.update(learned)
    refreshed = unique(natural(read(source/"full_refresh.csv")), key)
    stamps = unique((r for r in labels.values() if r["case"] == "0"),
                    lambda r: (r["room"], int(r["step"])))
    order = [(room, t) for room in ROOMS for t in range(2, 18, 3)]
    expected = {(r["frozen"], m, s) for r in stamps.values() for m, s in ARMS}
    if set(stamps) != set(order) or set(archived) != expected or set(refreshed) != expected:
        raise ValueError("different sets of prefixes or arms")
    for room, t in order:
        stamp = stamps[room, t]["frozen"]
        base = refreshed[stamp, "standard", 0]
        if (base["room"], int(base["step"])) != (room, t):
            raise ValueError("wrong natural prefix")
        group = {}
        for arm in ARMS:
            k = (stamp,) + arm
            row, old = refreshed[k], archived[k]
            if any(row[k] != base[k] or old[k] != base[k] for k in SUPPORT):
                raise ValueError("different query or support")
            if row["previous"] != old["state"] or row["action"] != old["action"]:
                raise ValueError("reassociation from different starting point")
            if int(row["all_ok10"]) - int(old["all_ok10"]) != int(row["paired_delta"]):
                raise ValueError("incorrect reassociation delta")
            if arm[0] in ("standard", "keep"):
                if (row["previous"] != row["state"]
                        or int(row["action"]) != (3 if arm[0] == "standard" else 0)
                        or any(float(old[f"x{i}"]) for i in range(8))
                        or any(row[k] != old[k] for k in METRICS)):
                    raise ValueError("changed zero-correction control")
            group[arm] = row
        gain = (float(archived[stamp, "standard", 0]["cost"])
                - float(archived[stamp, "analytic", 0]["cost"]))
        yield group, gain


def audit(source):
    check_folds(source)
    labels, grid, votes = load_grid(source)
    windows, by_arm = [], {arm: [] for arm in ARMS}
    for group, gain in load_natural(source, labels):
        base, keep, analytic = (group[m, 0] for m in CONTROLS)
        stamp = base["frozen"]
        delta = {arm: int(row["all_ok10"]) - int(base["all_ok10"]) for arm, row in group.items()}
        two = max(0, delta["analytic", 0])
        three = max(two, delta["keep", 0])
        # Natural return target x=0. Compare both-group vs neither-group
        # on *different* subsequent views. No pixel-level pairing is implied.
        query = sum(int(base[k])-int(keep[k]) for k in ("all_ok5", "all_ok10"))
        label = direction = ""
        if stamp in grid:
            label = int(grid[stamp]["score3"]) - int(grid[stamp]["score0"])
            direction = "agree" if label*query > 0 else "oppose" if label*query < 0 else "tie"
        windows.append(dict(room=base["room"], step=base["step"], query=base["query"], frozen=stamp,
                            rays=base["all_rays"], analytic_fit_gain=f"{gain:.9g}",
                            analytic_d10=delta["analytic", 0], reassoc_d10=analytic["paired_delta"],
                            keep_d10=delta["keep", 0], oracle2_d10=two, oracle3_d10=three,
                            sensor3_minus_0=label, query3_minus_0=query, direction=direction,
                            **{f"{m}_{s}_d10": delta[m, s] for m in MODELS for s in SEEDS}))
        for arm, row in group.items():
            d = delta[arm]
            refseed = arm[1]
            by_arm[arm].append(dict(room=row["room"], rays=int(row["all_rays"]),
                **{f"d_{k}": int(row[k])-int(base[k]) if row[k] else None for k in METRICS},
                win_standard=int(d > 0), win_analytic=int(d > delta["analytic", 0]),
                win_mlp=int(d > delta["mlp", refseed]) if refseed else None,
                win_plain=int(d > delta["plain", refseed]) if refseed else None,
                oracle2_extra=max(0, d-two), oracle3_extra=max(0, d-three),
                win_oracle2=int(d > two), win_oracle3=int(d > three)))
    summary = []
    for (mode, seed), rows in by_arm.items():
        for room in (*ROOMS, "pooled"):
            part = [r for r in rows if room == "pooled" or r["room"] == room]
            totals = {}
            for k in rows[0]:
                if k != "room":
                    values = [r[k] for r in part if r[k] is not None]
                    totals[k] = sum(values) if values else ""
            summary.append(dict(room=room, mode=mode, seed=seed, windows=len(part), **totals))
    return {"learning.csv": windows, "learning_summary.csv": summary, "learning_labels.csv": votes}


def save(source, folder):
    tables = audit(source)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder/name).exists() for name in tables):
        raise FileExistsError("choose a new output directory")
    for name, rows in tables.items():
        with (folder/name).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"results/s8")
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    save(args.source, args.folder)
