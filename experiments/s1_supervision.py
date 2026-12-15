"""Post-hoc sensor/reference audit of already frozen region decisions. No fitting or selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_patch_data import states, poses, CLIPS
from splatgain.decision import transitions, NEAR, CORRECT, MISS
from splatgain.real import bonn, vista
from splatgain.regional import groups, trial, evidence

POLICIES = ("both", "guard", "geometry_11", "geometry_29", "geometry_47")
METRICS = ("valid", "gain", "harm", "net", "new_misses", "correct_to_miss", "near_delta")
ZERO = np.zeros((4, 4), dtype=np.int64)


def table(old, new, depth, mask):
    return transitions(old[mask], new[mask], depth[mask], .1) if mask.any() else ZERO


def summarize(matrix):
    r, c = matrix.sum(1), matrix.sum(0)
    return [int(x) for x in (r.sum(), c[CORRECT]-matrix[CORRECT, CORRECT],
                             r[CORRECT]-matrix[CORRECT, CORRECT], c[CORRECT]-r[CORRECT],
                             c[MISS]-r[MISS], matrix[CORRECT, MISS], c[NEAR]-r[NEAR])]


def sign_matrix(old, new, raw, reference, common):
    """Rows: sensor harm/neutral/gain. Columns: reference harm/neutral/gain."""
    def delta(depth):
        z = depth[common].astype(float)

        def correct(prediction):
            p = prediction[common].astype(float)
            return ((p >= z-.1) & (p <= z+.1)).astype(int)

        return correct(new) - correct(old)

    both = 3*(delta(raw)+1) + delta(reference)+1
    return np.bincount(both, minlength=9).reshape(3, 3).tolist()


def audit(old, new, raw, reference=None, mask=None):
    """Same two renders on disjoint depth supports. No target can alter an action."""
    valid = (raw >= .12) & (raw <= 8.)
    out = {"raw": summarize(table(old, new, raw, valid))}
    if reference is None:
        return out
    ref = reference > 0
    common = valid & ref
    parts = {"raw_common": (raw, common), "ref_common": (reference, common),
             "raw_only": (raw, valid & ~ref), "ref_only": (reference, ref & ~valid),
             "ref_zero": (reference, ref & (raw == 0)), "ref": (reference, ref)}
    if mask is not None:
        parts["object"] = reference, ref & mask
        parts["object_ref_only"] = reference, ref & ~valid & mask
    for key, (depth, zone) in parts.items():
        out[key] = summarize(table(old, new, depth, zone))
    gap = raw.astype(float) - reference.astype(float)
    for key, zone in (("closer", gap < -.10), ("similar", abs(gap) <= .10), ("farther", gap > .10)):
        out[key] = sign_matrix(old, new, raw, reference, common & zone)
    return out


def bonn_queries(seq):
    """Reconstruct only cached query sensor Z using the released B1 timing correction."""
    import cv2
    root = seq.root / "static_close_far"
    gt = np.loadtxt(root / "groundtruth.txt")
    times, names = bonn._images(root, "depth")
    rays = bonn._depth_rays()
    rows = {}
    for q in seq.queries:
        j = int(np.argmin(abs(times-q["timestamp"])))
        if abs(times[j]-q["timestamp"]) > .02:
            raise ValueError("No synchronous depth")
        code = cv2.imread(str(root / names[j]), cv2.IMREAD_UNCHANGED)
        if code is None or code.dtype != np.uint16 or code.shape != rays.shape[:2]:
            raise ValueError("Missing cached Bonn raw query")
        aligned = bonn.align_depth(code, rays, bonn.camera_pose(gt, times[j]), np.asarray(q["T_wc"]))
        rows[q["id"]] = aligned[7::16, 7::16]
    return rows


def extra_depth(seq, rec):
    """VisTa channels excluded from the mapper. Read only the paired cached PNG."""
    query = rec["role"] == "query"
    key = "depth" if query else "reference"
    stamp = rec["wallclock_iso"].replace(":", "_")
    filename = f"data/{vista.FIELDS[key]}/{stamp}.png"
    raw = vista.read_sample(seq.root, filename, key)
    return raw[7::16, 7::16].astype(np.float32) / (1000. if query else 256.)


def depth(mapper, view):
    z = mapper.render(view).surface_depth.numpy()
    return np.where(z > 0., z, np.inf)


def regional_sum(counts, actions):
    if counts.shape != (len(actions), 17):
        raise ValueError("Unexpected evidence layout")
    effects = counts[:, 2:].reshape(len(actions), 3, 5)
    ids = np.flatnonzero(actions)
    gain, harm = effects[ids, actions[ids]-1, :2].sum(0)
    return [int(gain), int(harm), int(gain-harm)]


def pose_gap(frame, view):
    rotation = frame.pose[:3, :3].T @ view.pose[:3, :3]
    return [round(view.time-frame.time, 6),
            round(float(np.linalg.norm(frame.pose[:3, 3] - view.pose[:3, 3])), 6),
            round(float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1.)*.5, -1., 1.)))), 5)]


def evaluate(name, root, previous):
    factor = 1. if name == "bonn" else .256
    seq, frames, base, prefixes = states(root / CLIPS[name] / "sequence.json", factor)
    if seq.sha != previous["manifest"] or [m.fingerprint for m, _ in prefixes] != previous["states"]:
        raise ValueError("Different mapping prefix")
    # Derive all choices from saved decisions only. No network or access to any held-out depth here.
    commands = [{k: np.array(list(map(int, e["rows"][k]["actions"]))) for k in POLICIES}
                for e in previous["events"]]
    queries = poses(seq.scoring(), base, factor)
    if name == "bonn":
        query_raw = bonn_queries(seq)
        future_refs = {}
    else:
        query_raw = {r["id"]: extra_depth(seq, r) for r in seq.queries}
        future_refs = {r["id"]: extra_depth(seq, r) for i, r in enumerate(seq.maps) if i >= 3 and i % 3 != 1}
    hashes = {key: sha256(z.tobytes()).hexdigest() for key, z in {**query_raw, **future_refs}.items()}
    events = []
    for i, ((mapper, flags), frozen, q, actions) in enumerate(zip(
            prefixes, previous["events"], queries, commands, strict=True)):
        j = 3*i+2
        region = groups(mapper, flags["edge"], frames[j])
        trials = {k: trial(mapper, region, a) for k, a in actions.items()}
        if (q.uid != frozen["uid"] or mapper.last_time >= q.time or
                any(m.fingerprint != frozen["rows"][k]["state"] for k, m in trials.items())):
            raise ValueError("Different decision or query")
        row = dict(query=q.uid, pose_gaps={}, scores={k: {} for k in POLICIES})
        views = {"query": q}
        if j+3 < len(frames):
            views.update(f1=frames[j+1], f3=frames[j+3])
        for tag, view in views.items():
            row["pose_gaps"][tag] = pose_gap(frames[j], view)
            old = depth(mapper, view)
            if tag == "query":
                raw, ref = query_raw[q.uid], q.depth
            else:
                raw, ref = view.depth, future_refs.get(view.uid)
                counts = evidence(mapper, region, view)
            for k, model in trials.items():
                new = depth(model, view)
                out = audit(old, new, raw, ref, view.mask)
                if tag == "query":
                    test = table(old, new, q.depth, q.depth > 0)
                    np.testing.assert_array_equal(test, frozen["rows"][k]["full_10"])
                else:
                    out["separate"] = regional_sum(counts, actions[k])
                row["scores"][k][tag] = out
        events.append(row)
    return dict(extra_depth_sha256=hashes, events=events, matched=pool(events[:-1]))


def pool(events):
    """Average the two future map views inside each prefix. Omit unmatched final Q in all contrasts."""
    pooled = {}
    for arm in POLICIES:
        summaries = {}
        for label, keys in (("future", ("f1", "f3")), ("query", ("query",))):
            columns = events[0]["scores"][arm][keys[0]]
            rows = [e["scores"][arm][k] for e in events for k in keys]
            summaries[label] = {c: (np.sum([r[c] for r in rows], axis=0)/len(keys)).tolist()
                                for c in columns}
        pooled[arm] = summaries
    return pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh file")
    torch.set_num_threads(1)
    original = (ROOT / "results/s1/patch.json").read_bytes()
    previous = json.loads(original)["clips"]
    result = dict(scope="Offline only, fixed actions. Mean F1/F3 per prefix, final Q excluded in matched.",
                  patch_sha256=sha256(original).hexdigest(), metrics=METRICS,
                  separate=["gain", "harm", "net"], pose_gaps=["seconds", "metres", "degrees"],
                  sign_matrix="closer/similar/farther by raw minus reference vs +/-10cm. Rows raw, cols ref: -1,0,+1.",
                  clips={})
    for key in CLIPS:
        data = evaluate(key, args.work, previous[key])
        result["clips"][key] = data
        print(key, data["matched"]["both"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
