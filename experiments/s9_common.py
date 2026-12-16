"""Compare historical and S8 continuous policies on the four common VisTa clips.

This is a paired re-analysis of public scores, not a new mapping or timing run.
S7's old Bonn preprocessing differs from S8's. Keep those two rows separate and
never mix Bonn into the cross-batch pool. Preserve each policy seed as its own
comparison. The same query can be read at arrival and again in the final map.
"""
import argparse
import csv
from math import fsum, isfinite, log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VISTA = ("vista", "vista_new", "vista_b3", "meeting")
ROOMS = (*VISTA, "bonn")
CLOCKS = ("arrival", "final")
HISTORICAL = ("keep", "strong", *(f"{kind}_middle2_{seed}"
               for seed in (11, 29, 47) for kind in ("local", "fixed", "fixed_mlp", "fixed_wrong")))
REPEATED = ("standard", "profile", "sequential", "branch", "refresh", "reset")
TRANSFER = ("handoff", "veto")
AREAS = ("all", "edge", "obj")
SUPPORT = ("channels", *(f"{a}_rays" for a in AREAS))
COUNTS = tuple(f"{a}_{k}" for a in AREAS for k in ("ok10", "ok5", "ok2", "near", "miss"))
ERRORS = ("sse", *(f"{a}_sse" for a in AREAS))


def queries(room):
    ids = range(17, 102, 12) if room == "bonn" else range(4, 49 if room == "vista" else 25, 4)
    return [f"{i:04d}" for i in ids]


def load(path, table, rooms, arms):
    expected = {(r, q, t, a) for r in rooms for q in queries(r) for t in CLOCKS for a in arms}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["room"], row["query"], row["clock"], row["arm"]
            if key not in expected or key in table:
                raise ValueError(f"duplicate or unexpected record {key}")
            expected.remove(key)
            values = {}
            for k in (*SUPPORT, *COUNTS, *ERRORS):
                if k.startswith("obj_") and key[0] == "bonn":
                    if row[k] != "":
                        raise ValueError("Bonn has no object labels")
                    continue
                value = float(row[k]) if k in ERRORS else int(row[k])
                if not isfinite(value) or value < 0 or (value == 0 and k in (*SUPPORT, *ERRORS)):
                    raise ValueError(f"invalid {k} at {key}")
                values[k] = value
            table[key] = values
    if expected:
        raise ValueError(f"incomplete {path.name}")


def validate(table):
    """Validate denominators and matching control estimates, not raw pixel identity."""
    for (room, query, clock, arm), row in table.items():
        base = table[room, query, "arrival", "keep"]
        if any(row.get(k) != base.get(k) for k in SUPPORT):
            raise ValueError(f"different support for {room}/{query}/{arm}")
        if room in VISTA and arm == "standard":
            keep = table[room, query, clock, "keep"]
            if (any(row[k] != keep[k] for k in COUNTS)
                    or any(abs(row[k]-keep[k]) > 1e-10 for k in ERRORS)):
                raise ValueError(f"control drift at {room}/{query}/{clock}")


def summarize(table, rooms, clock, source, arm, control):
    def total(a):
        rows = [table[r, q, clock, a] for r in rooms for q in queries(r)]
        return {k: (fsum if k in ERRORS else sum)(row[k] for row in rows) for k in rows[0]}

    before, after = total(control), total(arm)
    out = dict(source=source, arm=arm, control=control, clock=clock,
               room="vista4" if rooms == VISTA else rooms[0],
               queries=sum(len(queries(r)) for r in rooms))
    out.update((k, before.get(k, "")) for k in SUPPORT)
    out.update(("delta_"+k, after[k]-before[k] if k in before else "") for k in COUNTS)
    # Equal support permits the ratio of pooled SSE. Never average per-view dB.
    for k, label in (("sse", "image"), ("edge_sse", "edge"), ("obj_sse", "obj")):
        out[f"delta_{label}_psnr_db"] = (f"{10*log10(before[k]/after[k]):.6f}" if k in before else "")
    return out


def assemble(results):
    table = {}
    load(results/"s7/views.csv", table, ROOMS, HISTORICAL)
    for room in ROOMS:
        for stem, arms in (("repeated", REPEATED), ("transfer", TRANSFER)):
            load(results/"s8"/f"{stem}_{room}.csv", table, (room,), arms)
    validate(table)
    groups = (("s7_views", HISTORICAL, "keep"), ("s8_repeated", REPEATED, "standard"),
              ("s8_transfer", TRANSFER, "standard"))
    return [summarize(table, rooms, clock, source, arm, control)
            for rooms in (VISTA, *((r,) for r in ROOMS)) for clock in CLOCKS
            for source, arms, control in groups for arm in arms]


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write(assemble(args.results), args.output)
