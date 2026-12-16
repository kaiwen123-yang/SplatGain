"""Reconcile sealed candidate sets, checksums, denominators and matched changes."""
from argparse import ArgumentParser
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s8_guard import ARMS, DERIVATIVES, DIAGNOSTICS, LOCAL, ROOMS, SEEDS, read, save

EXTRA = (*DERIVATIVES, *DIAGNOSTICS, *LOCAL)


def integer(rows, k):
    return sum(int(r[k]) for r in rows)


def dpsnr(old, new, key):
    if not old[0][key]:
        return ""
    a, b = (math.fsum(float(r[key]) for r in part) for part in (old, new))
    return round(10 * math.log10(a / b), 7)


def combine(folder, room, collection, initial):
    def load(tag):
        return read(folder / f"guard_{tag}{collection}_{room}.csv")

    rows = load("")
    old = [r for r in rows if r["method"] in ("keep", "original")]
    for tag, group in (("grad_", DERIVATIVES), ("diag_", DIAGNOSTICS), ("tile_", LOCAL)):
        if initial:
            break
        extra = load(tag)
        overlap = [r for r in extra if r["method"] not in group]
        if len(overlap) != len(old) or any(r != {k: s[k] for k in r}
                                           for r, s in zip(old, overlap, strict=True)):
            raise ValueError("supplement changed original replay")
        rows.extend(r for r in extra if r["method"] in group)
    if any(r["room"] != room for r in rows):
        raise ValueError("unmatched room")
    return rows


def summary(actions, views, room, initial=False):
    actions = [r for r in actions if r["room"] == room]
    views = [r for r in views if r["room"] == room]
    arms = ARMS if initial else ARMS + EXTRA
    out = []
    for seed in SEEDS:
        def get(method, clock):
            s = seed if method != "keep" else 0
            return [r for r in views if int(r["seed"]) == s and r["method"] == method
                    and r["clock"] == clock]
        original = [r for r in actions if r["method"] == "original" and int(r["seed"]) == seed]
        for method in arms:
            events = [r for r in actions if r["method"] == method and int(r["seed"]) == seed]
            for old, new in zip(original, events, strict=True):
                if any(old[k] != new[k] for k in ("batch", "last", "eligible", "born", "wide",
                                                   "source", "candidates")):
                    raise ValueError("changed inputs or actions")
                expected = 0 if method == "original" else (int(old["wide"]) + 3) // 4
                if int(new["veto"]) != expected or (new["source"] == new["executed"]) != (expected == 0):
                    raise ValueError("wrong number of effective interventions")
            for clock in ("arrival", "final"):
                keep, rows = get("keep", clock), get(method, clock)
                if len(keep) != len(events) or len(keep) != len({r["query"] for r in keep}):
                    raise ValueError("incomplete query set")
                for a, b in zip(keep, rows, strict=True):
                    if any(a[k] != b[k] for k in ("query", "points", "all_rays", "edge_rays",
                                                  "obj_rays", "rays", "common_both")):
                        raise ValueError("changed scoring denominator")
                    net = int(b["all_ok10"]) - int(a["all_ok10"])
                    if net != int(b["repair"]) - int(b["harm"]) or net != int(b["ref"]) + int(b["ref_missing"]):
                        raise ValueError("bad transition accounting")
                row = dict(room=room, seed=seed, method=method, clock=clock, queries=len(rows),
                           wide=integer(events, "wide"), veto=integer(events, "veto"),
                           overlap_joint=integer(events, "overlap_joint"),
                           valid=integer(keep, "all_rays"), common=integer(keep, "rays"),
                           dpsnr=dpsnr(keep, rows, "sse"), object_db=dpsnr(keep, rows, "obj_sse"))
                for k in ("all_ok10", "all_ok5", "all_ok2", "all_near", "all_miss",
                          "edge_ok10", "obj_ok10", "obj_ok5", "obj_ok2", "obj_near", "obj_miss"):
                    row[k] = integer(rows, k) - integer(keep, k) if rows[0][k] else ""
                for k in ("repair", "harm", "ref", "sensor", "ref_missing", "ref_gain_sensor_harm",
                          "ref_harm_sensor_gain", "far_flip", "edge_agree_ref", "edge_agree_sensor",
                          "ref_both", "sensor_both", "noalign_both", "persist_gain", "persist_harm",
                          "gain_to_harm", "harm_to_gain"):
                    row[k] = integer(rows, k) if rows[0][k] else ""
                for k in ("ref", "sensor"):
                    row[k + "_alone"] = integer(rows, k + "_gain_only") + integer(rows, k + "_harm_only")
                half = len(rows) // 2
                row["early_views"] = integer(rows[:half], "all_ok10") - integer(keep[:half], "all_ok10")
                row["late_views"] = row["all_ok10"] - row["early_views"]
                out.append(row)
    return out


def verify_objects(candidates, actions):
    lookup = {(r["room"], r["seed"], r["batch"], r["method"]): r for r in actions
              if r["room"] != "bonn" and r["method"] != "original"}
    if len(lookup) != len(candidates):
        raise ValueError("unmatched object audit size")
    for row in candidates:
        ref = lookup.pop((row["room"], row["seed"], row["batch"], row["method"]))
        if any(row[k] != ref[k] for k in ("wide", "veto", "candidates", "selected")):
            raise ValueError("object audit changed decisions")
        for label in ("object", "background"):
            if int(row[label + "_veto"]) > int(row[label + "_total"]):
                raise ValueError("invalid object support")


def pack(folder, output, initial):
    actions = [r for n in ROOMS for r in combine(folder, n, "actions", initial)]
    views = [r for n in ROOMS for r in combine(folder, n, "views", initial)]
    totals = [r for n in ROOMS for r in summary(actions, views, n, initial)]
    if not initial:
        candidates = [r for n in ROOMS[1:] for r in read(folder / f"guard_candidates_{n}.csv")]
        verify_objects(candidates, actions)
        save(output / "guard_candidates.csv", candidates)
    for suffix, table in (("actions", actions), ("views", views), ("summary", totals)):
        save(output / f"guard_{suffix}.csv", [r for r in table if r["method"] not in EXTRA])
        if not initial:
            save(output / f"guard_extra_{suffix}.csv", [r for r in table if r["method"] in EXTRA])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    pack(args.folder, args.output, args.initial)
