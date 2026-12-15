"""Exploratory VisTa3D scale sensitivity. No changes to the original pose records."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_video_audit import CLIPS, METHODS, replay
from splatgain.b3.policy import Policy
from splatgain.decision import CORRECT, transitions
from splatgain.real.mapping import State
from splatgain.real.metrics import _edges
from splatgain.real.replay import Replay
from splatgain.real.verify import load

FACTOR = .256


def scaled(frame, origin):
    pose = frame.pose.copy()
    pose[:3, 3] = origin + FACTOR * (frame.pose[:3, 3] - origin)
    return replace(frame, pose=pose)


def remap(frames, scene, method):
    p = Policy(method, ROOT / "results/b3/models", scene)
    states, record, state = [], [], State.empty()
    for frame in frames:
        state = p.update(state, frame)
        states.append(state)
        record.append(dict(used_model=p.used_model, kept=p.last_ids.tolist(), after=state.fingerprint))
    return states, record


def diagnostics(records):
    route = records["route_interaction_fill"]
    simple = records["top36_fill"]
    return dict(
        model_calls={m: sum(int(x["used_model"]) for x in rows) for m, rows in records.items()},
        selected={m: [len(x["kept"]) for x in rows] for m, rows in records.items()},
        route_same_as_simple=sum(a["after"] == b["after"] and a["kept"] == b["kept"]
                                 for a, b in zip(route, simple, strict=True)))


def counts(table):
    left, right = table.sum(1), table.sum(0)
    return dict(states=right.tolist(), gain=int(right[CORRECT] - table[CORRECT, CORRECT]),
                harm=int(left[CORRECT] - table[CORRECT, CORRECT]),
                net=int(right[CORRECT] - left[CORRECT]))


def compare(views, queries, cm, region):
    totals = {m: np.zeros((4, 4), dtype=np.int64) for m in METHODS}
    rows = []
    for branch, q in zip(views, queries, strict=True):
        gt = q.depth.astype(float)
        use = np.isfinite(gt) & (gt > 0)
        if region == "object":
            use &= q.mask
        elif region == "edge":
            use = _edges(gt, use, .10)
        row = {}
        for m in METHODS:
            table = (transitions(branch["b1"][use], branch[m][use], gt[use], cm / 100)
                     if use.any() else np.zeros((4, 4), dtype=np.int64))
            totals[m] += table
            row[m] = counts(table)
        rows.append(row)
    return dict(valid=int(totals["b1"].sum()), methods={m: counts(t) for m, t in totals.items()},
                transitions={m: t.tolist() for m, t in totals.items()}, per_query=rows)


def check_original(report, previous, quality, when, cm, region):
    """Prefix/final per-query checks plus region-specific final transition tables."""
    for m in METHODS:
        for row, q in zip(report["per_query"], previous["queries"], strict=True):
            expected = q[cm][when][m]
            if region == "full":
                if any(v != expected[k] for k, v in row[m].items()):
                    raise ValueError("Original query mismatch")
            elif row[m]["net"] != expected[region + "_net"]:
                raise ValueError("Original region mismatch")
        if when == "final":
            reference = quality[m]["end"][cm][region]["transitions"]
            np.testing.assert_array_equal(report["transitions"][m], reference)


def audit(work, scene, previous, quality):
    folder = work / CLIPS[scene]
    r = Replay(folder / "sequence.json", folder / "tx02", "cpu")
    report = ROOT / "results/real_v1/vista_report.json.gz" if scene == "vista" else folder / "report02.json"
    if (r.seq.sha != previous["sequence_sha256"] or r.seq.info["frames"][0]["role"] != "map"
            or load(report)["query_hashes"] != {q.uid: q.fingerprint for q in r.queries}):
        raise ValueError("Changed sequence or reference")
    origin = r.frames[0].pose[:3, 3]
    n = [sum(f.time < q.time for f in r.frames) for q in r.queries]
    if n != list(range(3, len(r.frames) + 1, 3)):
        raise ValueError("Unexpected chronology")
    result = dict(manifest=r.seq.sha, queries=[q.uid for q in r.queries], prefix_updates=n)
    for arm in ("original", "scale0256"):
        if arm == "original":
            states = {m: replay(r, scene, m, quality[m]) for m in METHODS}
            records = {m: quality[m]["committed"] for m in METHODS}
            queries = r.queries
        else:
            frames = [scaled(f, origin) for f in r.frames]
            states, records = {}, {}
            for m in METHODS:
                states[m], records[m] = remap(frames, scene, m)
            queries = [scaled(q, origin) for q in r.queries]
        d = result[arm] = dict(final_hash={m: s[-1].fingerprint for m, s in states.items()},
                               diagnostics=diagnostics(records),
                               final_points={m: len(s[-1].points) for m, s in states.items()})
        for when in ("prefix", "final"):
            views = []
            for j, q in zip(n, queries, strict=True):
                idx = j - 1 if when == "prefix" else -1
                views.append({m: r.mapper(s[idx].points, q.K, q.pose, q.size)[0][..., 4]
                              for m, s in states.items()})
            d[when] = {}
            for cm in ("10", "5"):
                scores = d[when][cm] = {}
                for region in ("full", "object", "edge"):
                    table = compare(views, queries, int(cm), region)
                    if arm == "original":
                        check_original(table, previous, quality, when, cm, region)
                    elif table["valid"] != result["original"][when][cm][region]["valid"]:
                        raise ValueError("Reference support changed")
                    scores[region] = table
        print(scene, arm, d["final"]["10"]["full"]["methods"], flush=True)
    return result


def run(work):
    quality = load(ROOT / "results/b3/quality.json")
    earlier = load(ROOT / "results/s1/video_audit.json")["clips"]
    return dict(scope="Post-hoc sensitivity on three used VisTa3D clips, CPU, no training.",
                translation_scale=FACTOR, origin="first map camera, map and query translations only",
                states=["near", "correct", "far", "miss"],
                comparison="same-arm B1 to each policy, identical reference rays, no timing claim",
                clips={s: audit(work, s, earlier[s], quality[s]) for s in CLIPS if s != "bonn"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    data = run(args.work)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
