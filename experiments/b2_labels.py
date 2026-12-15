"""Offline only. True leave-two-out interventions and independent set checks."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.mapping import State, optimize, save_json
from splatgain.real.verify import load, check
from splatgain.real.replay import Replay
from splatgain.b2.features import features


def correct(replay, state):
    """Score on exactly the B1 query rays at the primary 10cm threshold."""
    s = 0
    for q in replay.queries:
        depth = replay.renderer(state.points, q.K, q.pose, q.size)[0][..., 4].astype(float)
        z = q.depth.astype(float)
        s += int(np.count_nonzero((z > 0) & np.isfinite(z) & (depth >= z-.1) & (depth <= z+.1)))
    return s


def collect(path, key, output):
    replay = Replay(path/"sequence.json", path/"tx02", "cuda")
    probes = load(ROOT/f"results/real_v1/{key}_probes.json.gz")
    archive = load(ROOT/f"results/real_v1/{key}_report.json.gz")
    check(archive["query_hashes"] == {q.uid: q.fingerprint for q in replay.queries}, "query drift")
    output.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(replay.frames):
        rec = replay.records[i]
        if rec["n_extra"] == 0:
            continue
        dest = output/f"{i:03}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        old, a = replay.read(i)
        pre = replay.mapper(old.points, frame.K, frame.pose, frame.size)[0]
        f, edges, attrs, far, _ = features(frame, a, pre)
        base = old.add(a["base"])
        pts = a["extra"]
        n = len(pts)
        def branch(drop):
            keep = np.ones(n, dtype=bool)
            keep[list(drop)] = False
            return optimize(base.add(pts[keep]), frame, replay.cfg, replay.mapper)
        full = branch([])
        check(rec["after"] == full.fingerprint == probes[i]["after"], "bad branch")
        count = correct(replay, full)
        reference = archive["events"][i]["scores"]["paired"]["10cm"]["regions"]["full"]
        check(count == reference["new"]["correct"], "wrong count")
        m = np.array([p["net"] for p in probes[i]["points"]])
        check(len(m) == n and n == 48, "different candidate count")
        diff = []
        for left, right in np.vstack([edges, far]):
            pair = correct(replay, branch([left, right]))
            diff.append(pair - count + m[left] + m[right])
        # Independent sets for a truncation check; never used to fit the heads.
        rng = np.random.default_rng(3400+i)
        sets = np.stack([rng.choice(n, 12, replace=False), edges[:6].ravel()])
        # Endpoints can repeat. Complete the second set using stable physical IDs.
        sets[1] = list(dict.fromkeys([*sets[1], *range(n)]))[:12]
        actual = np.array([correct(replay, branch(ids)) - count for ids in sets])
        np.savez(dest, f=f, edges=edges, attrs=attrs, m=m, interaction=np.array(diff[:len(edges)]),
                 control_edges=far, far=np.array(diff[len(edges):]), sets=sets, actual=actual,
                 frame_id=frame.uid, full_hash=rec["after"], nref=reference["valid_depth"])
        print(key, i, count, sum(x != 0 for x in diff), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("bonn", "vista"))
    p.add_argument("--root", type=Path, default=Path("work/real"))
    p.add_argument("--out", type=Path, default=Path("work/b2/labels"))
    a = p.parse_args()
    collect(a.root/a.scene, a.scene, a.out/a.scene)
