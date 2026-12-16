"""Post-seal intervention rates on centers consistent with the next object view."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s8_guard import ROOMS, SEEDS, S6, Tiled, digest, save, seal
from splatgain.layer_guard import DERIVATIVES, DIAGNOSTICS, vetoes, tile_vetoes


def support(points, q, pose):
    """No inference about unseen centers. Classify only near the independently scored surface."""
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    uvz = p @ q.K.T
    x, y = np.rint(uvz[:, :2] / np.maximum(p[:, 2:], .05)).astype(np.int64).T
    h, w = q.size
    inside = (p[:, 2] > .05) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    hit = inside & (q.depth[y, x] > 0) & (np.abs(q.depth[y, x] - p[:, 2]) <= .10)
    return hit & q.mask[y, x], hit & ~q.mask[y, x]


def run(room, work):
    from experiments.s4_deadline import frames
    seq, items, origin, factor = frames(room, work)
    doc = json.loads((S6 / "cap" / f"{room}.json").read_bytes())
    if doc["manifest"] != seq.sha:
        raise ValueError("unmatched manifest")
    records = {s: doc["arms"][f"fixed_middle2_{s}"]["events"] for s in SEEDS}
    decisions = {}

    def capture(batch, seed, code, group, scores):
        blocked = vetoes(code, scores, seed, batch)
        blocked.update(vetoes(code, scores, seed, batch, group=DERIVATIVES))
        blocked.update(vetoes(code, scores, seed, batch, group=DIAGNOSTICS))
        blocked.update(tile_vetoes(code, group, scores, seed, batch))
        decisions[batch, seed] = np.flatnonzero(code == 6), blocked

    backend = Tiled("cpu", build_dir=work / "s8/guard/native")
    paths, _ = seal(room, items, records, DERIVATIVES, backend, capture=capture)
    rows = []
    for i, q in enumerate(seq.scoring()):
        if sum(f.time < q.time for f in items) != 3 * (i + 1):
            raise ValueError("wrong next observation")
        pose = np.linalg.inv(origin) @ q.pose
        pose[:3, 3] *= factor
        for seed in SEEDS:
            ids, selections = decisions[i, seed]
            obj, bg = support(paths["keep", 0][i]["center"][ids], q, pose)
            for method, veto in selections.items():
                pos = np.searchsorted(ids, veto)
                if not np.array_equal(ids[pos], veto):
                    raise ValueError("not a proposed expansion")
                rows.append(dict(room=room, seed=seed, batch=i, query=q.uid, method=method,
                                 wide=len(ids), veto=len(veto), object_total=obj.sum(),
                                 object_veto=obj[pos].sum(), background_total=bg.sum(),
                                 background_veto=bg[pos].sum(), candidates=digest(ids),
                                 selected=digest(veto)))
    return rows


if __name__ == "__main__":
    import cv2
    import torch
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("room", choices=ROOMS[1:])
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    save(args.output / f"guard_candidates_{args.room}.csv", run(args.room, args.work))
