"""Read-only influence diagnostics from released B1/B2 counts. No model or images."""
import argparse
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"
CONTRASTS = {
    "primary": ("quality", "interaction", "unary"),
    "refill": ("extension", "interaction_fill", "unary_fill"),
    "routed": ("route", "route_interaction_fill", "route_unary_fill"),
    "extra": ("holdout", "route_interaction_fill", "route_unary_fill"),
}
STATES = ("near", "correct", "far", "miss")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def direction(row):
    """Changes in the counts of four mutually exclusive states, versus B1."""
    n = row["valid_depth"]
    if n == 0:
        return None
    table = row["transitions"]
    old = list(map(sum, table))
    new = list(map(sum, zip(*table, strict=True)))
    require(len(old) == len(new) == 4 and sum(old) == n, "Bad region counts")
    delta = {name: b-a for name, a, b in zip(STATES, old, new)}
    require(delta["correct"] == row["net_count"] and sum(delta.values()) == 0, "Bad delta")
    return dict(n=n, delta=delta, repaired=row["gain_count"], damaged=row["harm_count"],
                correct_to_near=table[1][0], correct_to_far=table[1][2], correct_to_miss=table[1][3])


def decompose(plus, minus, probe, finite):
    """Explain V(on)-V(off) inside the original 48 actions, after both optimizer steps."""
    require(probe["event"] == finite["event"] == plus["event"] and
            probe["after"] == finite["full"], "Mismatched intervention background")
    m = {p["local_id"]: p["net"] for p in probe["points"]}
    a, b = set(plus["kept"]), set(minus["kept"])
    require(len(a) == len(b) == 36 and a | b <= m.keys(), "Not the original 48-to-36 policy")
    unary = sum(m[i] for i in a) - sum(m[i] for i in b)
    # The quadratic monomial is active only when both endpoints were removed.
    pair = sum(value * (int(not a.intersection(edge)) - int(not b.intersection(edge)))
               for edge, value in zip(finite["edges"], finite["second"], strict=True))
    return dict(single=unary, measured_pairs=pair,
                remainder=plus["net"] - minus["net"] - unary - pair)


def analyze(arms, on, off, frames, probe=None, finite=None):
    plus, minus = arms[on], arms[off]
    for arm in (plus, minus):
        require([r["event"] for r in arm["committed"]] == list(range(len(frames))), "Different frames")
    events = []
    for p, q in zip(plus["frozen"], minus["frozen"], strict=True):
        idx = p["event"]
        require(q["event"] == idx and p["valid"] == q["valid"] > 0, "Unpaired event")
        d = p["net"] - q["net"]
        require(d == p["recovered"] - q["recovered"] - p["damaged"] + q["damaged"],
                "Net effect does not match gain and harm")
        row = dict(event=idx, frame=frames[idx], valid=p["valid"],
                   kept_changed=set(p["kept"]) != set(q["kept"]),
                   on_net=p["net"], off_net=q["net"], delta=d,
                   recovered_delta=p["recovered"] - q["recovered"],
                   damaged_delta=p["damaged"] - q["damaged"])
        if probe is not None:
            row["parts"] = decompose(p, q, probe[idx], finite[idx])
        events.append(row)
    require(len({row["event"] for row in events}) == len(events), "Duplicate events")
    gross = sum(row["delta"] for row in events)
    positive = [row for row in events if row["delta"] > 0]
    top = max(positive, key=lambda r: (r["delta"], -r["event"]), default=None)
    summary = dict(n=len(events), win=len(positive),
                   tie=sum(r["delta"] == 0 for r in events),
                   loss=sum(r["delta"] < 0 for r in events),
                   changed=sum(r["kept_changed"] for r in events),
                   total=gross, max_positive_event=top["event"] if top else None,
                   max_positive=top["delta"] if top else None,
                   without_max_positive=gross - top["delta"] if top else None)
    if probe is not None:
        summary["parts"] = {k: sum(r["parts"][k] for r in events) for k in events[0]["parts"]}
    return dict(on=on, off=off, frozen_summary=summary, frozen_events=events)


def build():
    pairs = read(ROOT/"b2/finite_pairs.json")
    inputs = read(ROOT/"b2/cost_route.json")["scenes"]
    out = {}
    for phase, (file, on, off) in CONTRASTS.items():
        for scene, arms in read(ROOT/f"b2/{file}.json").items():
            args = []
            if phase == "primary":
                probes = read(ROOT/f"real_v1/{scene}_probes.json.gz")
                args = [{r["event"]: r for r in probes},
                        {r["event"]: r for r in pairs[scene]["records"]}]
            frame_ids = inputs[scene]["pairs"][0]["A"]["map_ids"]
            section = analyze(arms, on, off, frame_ids, *args)
            section["terminal_vs_b1"] = {
                name: {cm: {region: direction(row) for region, row in masks.items()}
                       for cm, masks in branch["end"].items()}
                for name, branch in arms.items()}
            out.setdefault(phase, {})[scene] = section
    return dict(
        protocol="Fixed B1 contexts, same weights on minus off, 10 cm full-view net counts. "
                 "Excluding the largest positive event is a sensitivity check only, not a refit or roll-out.",
        scope="Terminal counts compare each policy to B1 (5/10 cm, all regions). "
              "Null = no valid depth reference, or no positive event. Near/far/miss deltas are "
              "net state-count changes, not independent obstacles. Decomposition uses primary "
              "48-to-36 only. Remainder combines omitted edges and higher orders.",
        contrasts=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    result = build()
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    for phase, pieces in result["contrasts"].items():
        for scene, piece in pieces.items():
            print(phase, scene, piece["frozen_summary"])
