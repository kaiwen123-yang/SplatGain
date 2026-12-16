"""Store replayable projected near layers and ordered transmittance witnesses.

Full screen records stay in local work. Public CSVs contain counts and digests.
Any integer ray can be reconstructed exactly from a local near-layer file.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3_bench import reference_transform, save
from experiments.v3_map_seed import SeedMap, arrays, pairs, poses, read, role, setup, verify_track
from splatgain.real.sequence import digest
from splatgain.tiled import project
from splatgain.v3.tum import K
from splatgain.v3b_map_projection import project_bounded, ray


def archive(path, data, ids, size, pixels):
    """Keep all projected centres and five complete ray traces, including empty rays."""
    arrays = dict(screen=data, ids=ids, size=np.asarray(size), pixels=np.asarray(pixels))
    w, h = size[::-1]
    results = []
    for j, pixel in enumerate(pixels):
        hit = ray(data, ids, pixel)
        arrays.update({f"p{j}_"+k: v for k, v in hit.items()})
        x, y, z = hit["uvz"].T
        off = (x < 0) | (x > w-1) | (y < 0) | (y > h-1)
        crossing = np.flatnonzero(hit["after"] <= .5)
        through = hit["after"][-1] if len(z) else 1.
        balance = abs(1.-hit["weight"].sum()-through)
        if balance > 1.e-10 or (np.diff(z) < 0).any():
            raise ValueError("transmission not conserved or incorrect ordering")
        k = crossing[0] if len(crossing) else None
        results.append(dict(probe=j, u=pixel[0], v=pixel[1], near_centres=len(ids),
                            touches=len(z), offscreen=int(off.sum()), alpha30=float(1-through),
                            weight06=float(hit["weight"][z <= .06].sum()),
                            offscreen_mass=float(hit["weight"][off].sum()),
                            first_z=float(z[k]) if k is not None else "",
                            first_offscreen=int(off[k]) if k is not None else "",
                            balance=balance, witness_sha=digest(*hit.values())))
    stage = path.with_suffix(".tmp")
    with stage.open("wb") as out:
        np.savez(out, **arrays)
    stage.replace(path)
    return results


def replay(path, x, y):
    with np.load(path, allow_pickle=False) as data:
        h, w = data["size"]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("pixel out of range")
        return ray(data["screen"], data["ids"], (x, y))


def run(scene, a):
    key = scene[2:] if scene in ("1_desk", "1_xyz") else scene
    root = a.tum/f"rgbd_dataset_freiburg{scene}"
    packets, _ = pairs(root)
    trace = verify_track(packets, read(a.prior/"track"/key/"C7"/"track.csv"))
    truth = poses(root, [t for t, _, _ in packets])
    anchor, align = reference_transform(packets, truth, trace)
    job = a.prior/"coupled"/f"{scene}_C7"
    ledger, = read(job/"provenance.csv")
    path = job/"D5_k32.npz"
    if not path.exists():
        path = a.prior/"opt"/f"{scene.removeprefix('1_')}_C7"/"D5_k32.npz"
    models = dict(D0=SeedMap.load(a.prior/"bench"/f"{scene}_C7"/"map.npz"),
                  D5=SeedMap.load(path))
    if models["D0"].fingerprint != ledger["input_sha"] or models["D5"].fingerprint != ledger["output_sha"]:
        raise ValueError("unmatched camera or window")
    h, w = 480, 640
    pixels = [(320, 240), (160, 120), (480, 120), (160, 360), (480, 360)]
    snapshots = a.folder/scene
    snapshots.mkdir(exist_ok=True, parents=True)
    rows, missing = [], []
    for i, (stamp, _, _) in enumerate(packets):
        if role(i, 40) != "query":
            continue
        if stamp not in truth:
            missing.append(dict(scene=scene, index=i, reason="missing_reference"))
            continue
        T = align @ truth[stamp]
        for name, model in models.items():
            field = arrays(model)
            z = (field["center"]-T[:3, 3]) @ T[:3, 2]
            idx = np.flatnonzero((z > .05) & (z <= .3))
            near = {k: value[idx] for k, value in field.items()}
            for renderer in ("raw", "bounded"):
                data, ids, _ = (project(near, K, T) if renderer == "raw" else
                                project_bounded(near, K, T, (h, w)))
                local = snapshots/f"{i}_{name}_{renderer}.npz"
                records = archive(local, data, ids, (h, w), pixels)
                if digest(*replay(local, *pixels[0]).values()) != records[0]["witness_sha"]:
                    raise ValueError("changed local trace on reload")
                rows.extend(dict(scene=scene, index=i, anchor=anchor, map=name, renderer=renderer, **r)
                            for r in records)
    print(scene, len(rows), "witness rows", len(missing), "missing", flush=True)
    return rows, missing


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tum", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("scenes", nargs="+")
    a = p.parse_args()
    setup()
    rows, missing = [], []
    for scene in a.scenes:
        items, skipped = run(scene, a)
        rows.extend(items)
        missing.extend(skipped)
    save(a.output/"rays.csv", rows)
    if missing:
        save(a.output/"unscored.csv", missing)
