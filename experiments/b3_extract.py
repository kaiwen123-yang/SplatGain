"""Offline B3 supervision from independent B1 replays on identical query rays.

One local NPZ per nonempty event. Single and double are integer counts with
axes [intervention, view, deleted-state, full-state]. No inference reads these.
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b2.features import features, N_EDGES
from splatgain.decision import CORRECT, _states
from splatgain.real.mapping import Config, optimize
from splatgain.real.render import Renderer
from splatgain.real.replay import Replay
from splatgain.real.verify import check, load

TOL = .10


def reference(depth):
    """Keep only valid reference rays, with the B1 float64 threshold convention."""
    truth = np.asarray(depth, dtype=np.float64)
    check(truth.ndim == 2, "Expected an image")
    mask = (truth > 0) & np.isfinite(truth)
    return mask, truth[mask]


def states(pred, ref):
    mask, truth = ref
    check(pred.shape == mask.shape, "Mismatched query grids")
    return _states(pred[mask].astype(np.float64), truth, TOL)


def transition_counts(deleted, full):
    """The row is the omission control; the column is the committed branch."""
    check(deleted.shape == full.shape, "Unpaired states")
    return np.bincount(4*deleted + full, minlength=16).reshape(4, 4)


def net(t):
    return t[..., :, CORRECT].sum(-1) - t[..., CORRECT, :].sum(-1)


def verify_tables(single, double, edges, full_counts, b1_tables, second):
    """Recompose *raw* counts, never an average of per-view rates."""
    views = len(full_counts)
    check(single.shape == (len(b1_tables), views, 4, 4), "Unexpected single count")
    check(double.shape == (len(edges), views, 4, 4), "Unexpected double count")
    for t in (single, double):
        check(t.dtype.kind in "iu" and (t >= 0).all(), "Invalid count table")
        check((t.sum(-2) == full_counts).all(), "Wrong committed marginal in a query")
    check(np.array_equal(single.sum(1), b1_tables), "Single deletion differs from B1")
    # N_ij=V(A)-V(A minus {i,j}) is the joint deletion loss.
    # I_ij=m_i+m_j-N_ij. Summing over all views must recover the B2 label.
    m = net(single)
    i, j = edges.T
    interaction = m[i] + m[j] - net(double)
    check(np.array_equal(interaction.sum(1), second), "Double deletion differs from B2")


def event(replay, mapper, i, ref, probe, finite, report):
    frame, rec = replay.frames[i], replay.records[i]
    old, action = replay.read(i)
    check(rec["after"] == report["after"] == probe["after"] == finite["full"],
          "Reference state mismatch")
    check(rec["action"] == report["action"] and rec["before"] == report["before"]
          and probe["event"] == i == finite["event"] and probe["tol"] == TOL
          and frame.uid == finite["frame"], "Wrong event or threshold")
    pred, _ = mapper(old.points, frame.K, frame.pose, frame.size)
    f, edges, attrs, _, _ = features(frame, action, pred)
    check(len(edges) == N_EDGES and np.array_equal(edges, finite["edges"]), "Changed edge IDs")
    pts = action["extra"]
    check(len(pts) == len(probe["points"]) == 48, "Wrong candidate count")
    for k, p in enumerate(probe["points"]):
        check(p["local_id"] == k and p["pixel"] == action["peak_pixels"][k]
              and p["rgb_mse"] == action["peak_scores"][k], "Peak ID drift")
    base = old.add(action["base"])

    def branch(drop):
        keep = np.ones(len(pts), dtype=bool)
        keep[list(drop)] = False
        return optimize(base.add(pts[keep]), frame, replay.cfg, mapper)

    def labels(state, v):
        q = replay.queries[v]
        image = replay.renderer(state.points, q.K, q.pose, q.size)[0]
        return states(image[..., 4], ref[v])

    full = branch([])
    check(full.fingerprint == rec["after"], "Full update did not reproduce B1")
    committed = [labels(full, v) for v in range(len(ref))]
    counts = np.stack([np.bincount(x, minlength=4) for x in committed])
    nref = np.array([len(z) for _, z in ref])
    check(np.array_equal(counts.sum(1), nref), "Changed support")
    baseline = report["scores"]["paired"]["10cm"]["regions"]["full"]
    check(nref.sum() == baseline["valid_depth"] and np.array_equal(
        counts.sum(0), np.asarray(baseline["transitions"]).sum(0)), "B1 full state drift")

    def counts_for(drop):
        other = branch(drop)
        return np.stack([transition_counts(labels(other, v), full_view)
                         for v, full_view in enumerate(committed)])

    single = np.stack([counts_for([k]) for k in range(len(pts))])
    double = np.stack([counts_for(pair) for pair in edges])
    b1_tables = np.array([p["transitions"] for p in probe["points"]])
    verify_tables(single, double, edges, counts, b1_tables, finite["second"])
    return dict(single=single, double=double, edges=edges, f=f, attrs=attrs, nref=nref,
                poses=np.stack([q.pose for q in replay.queries]),
                query_ids=np.array([q.uid for q in replay.queries]),
                frame_id=frame.uid, full_hash=rec["after"], event=i,
                threshold=TOL, full_counts=counts)


def collect(scene, root, out, device="cuda"):
    start = perf_counter()
    dest = out/scene
    if dest.exists():
        raise FileExistsError(f"Choose a fresh --out directory, {scene} already present")
    src = root/scene
    replay = Replay(src/"sequence.json", src/"tx02", device)
    mapper = Renderer("fast_cpu", replay.cfg.q)
    probes = load(ROOT/f"results/real_v1/{scene}_probes.json.gz")
    release = load(ROOT/f"results/real_v1/{scene}_report.json.gz")
    finite = load(ROOT/"results/b2/finite_pairs.json")[scene]["records"]
    check(replay.cfg == Config() and replay.seq.sha == release["sequence_sha256"],
          "Different B1 sequence or configuration")
    check(len(probes) == len(replay.records) == len(release["events"]), "Missing events")
    check([q.uid for q in replay.queries] == release["query_ids"] and
          {q.uid: q.fingerprint for q in replay.queries} == release["query_hashes"], "Query drift")
    check([e["index"] for e in replay.records if e["n_extra"]] ==
          [e["event"] for e in finite], "Active events changed")
    ref = [reference(q.depth) for q in replay.queries]
    dest.mkdir(parents=True, exist_ok=False)
    ns, nd = 0, 0
    for row in finite:
        i = row["event"]
        data = event(replay, mapper, i, ref, probes[i], row, release["events"][i])
        with (dest/f"{i:03d}.npz").open("xb") as fp:
            np.savez_compressed(fp, **data)
        ns += len(data["single"])
        nd += len(data["double"])
        print(f"{scene} event={i} checked {ns} singles, {nd} pairs", flush=True)
    print(f"{scene}: {len(finite)} events, {len(ref)} views, "
          f"{(ns+nd)*len(ref)} tables, {perf_counter()-start:.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["bonn", "vista"])
    parser.add_argument("--root", type=Path, default=Path("work/real"))
    parser.add_argument("--out", type=Path, default=Path("work/b3/labels"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    collect(args.scene, args.root, args.out, args.device)
