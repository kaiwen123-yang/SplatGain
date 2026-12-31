"""Raw RGB-D -> trajectories and independently readable two-bank fields. No evaluation dependencies."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import struct
import time

from .v7_stream import prep, digest


def infer_pair(src, dest, model, limit, cap, policy, width, lean=False, ratio=1.65,
               clearance=None, support_threads=4, color_batch=2, adjoint=None):
    import numpy as np
    import torch
    from .v7_service import unpack_stream
    from .v3x_compact import unpack
    from .v8_groups import proposals, pack
    from .v8_witness import evidence
    from .v5_wire import encode

    def tensor(x, dtype=torch.float):
        return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=dtype)

    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()

    start = stamp()
    c, z, k, t, _ = unpack_stream(src)
    trajectory = t
    n = len(t)
    if width == 160:
        table = np.memmap(src/"coarse.bin", offset=16, mode="r",
                          dtype=[("rgb","u1",(120,160,3)),("z","<u2",(120,160))])
        assert len(table) == n
        c, z, k = table["rgb"], table["z"], [131.25,131.25,79.625,59.625]
    use = np.arange(n) if not limit else np.linspace(0, n-1, min(n, limit)).round().astype(int)
    assert len(np.unique(use)) == len(use)
    t = tensor(t[use])
    rgb = tensor(c[use], torch.uint8)
    raw = tensor(z[use], torch.float)
    mm = torch.where((raw >= 1500) & (raw <= 40000), (raw * .2).round(), 0.).int()
    labels = tensor(np.arange(len(t)) >= len(t)//2, torch.long)
    old = tensor(unpack((dest/"seed.sg16").read_bytes()))
    new = proposals(t, k, mm, rgb, int(ratio*len(old)))
    ready = stamp()
    tile = 4 if width == 160 else 8
    if model is None:
        features = {}
        views = ready
    elif lean:
        from .v8_sparse import attach
        del raw
        features = pack(old, new, None, None, t, k, mm, rgb, cap=cap, tile=tile)
        views = stamp()
        attach((old, new), features, t, k, mm, rgb, labels)
        if policy == "learned":
            del rgb, mm
        torch.cuda.empty_cache()
    else:
        evidence_all = evidence(torch.cat([old, new]), t, k, mm, rgb, labels, count=min(8, len(t)//2))
        views = stamp()
        ea, eb = evidence_all.split((len(old),len(new)))
        features = pack(old, new, ea, eb, t, k, mm, rgb, cap=cap, tile=tile)
    arranged = stamp()
    groups = 0
    if model is None:
        output = [old,new]
    else:
        groups = len(features["x"])
        with torch.no_grad():
            output, _, _ = model((old, new), features, chunk=12 if lean else 144)
    learned = stamp()
    if policy == "expose":
        from .v8_exposure import gather, revise
        ids = tensor(np.linspace(0, len(t)-1, min(32, len(t))).round().astype(int), torch.long)
        impact, _ = gather(output, t, k, mm, rgb, ids, batch=1 if lean else 4)
        output[1] = revise(output[1], impact, "combined")
    adjusted = stamp()
    # Deployment quantizes once, after the update, using the new field bounds.
    first, second = (encode(g.detach().cpu().numpy()) for g in output)
    encoded = time.perf_counter()
    if policy.startswith("guard"):
        from .v8_finish import protect
        del old, new, features, output
        torch.cuda.empty_cache()
        first, second = protect((first,second),src,trajectory,clearance,support_threads,policy,color_batch,adjoint)
    finished = time.perf_counter()
    file = dest/"field.bin"
    with file.open("xb") as stream:
        stream.write(struct.pack("<I", len(first)))
        stream.write(first)
        stream.write(second)
    receipt = dict(frames=n, detail=len(t), width=width, total_old=(len(first)-72)//20,
                   total_new=(len(second)-72)//20, groups=groups,
                   size=file.stat().st_size, field=digest(file), inputs_s=ready-start,
                   support_s=arranged-views if lean else views-ready,
                   pairing_s=views-ready if lean else arranged-views, solver_s=learned-arranged,
                   correction_s=adjusted-learned+finished-encoded, pack_s=encoded-adjusted+time.perf_counter()-finished)
    return receipt


def pipeline(folders, destination, native, weights, checksum, kind, mode, limit, cap, threads, width,
             lean=False, ratio=1.65,clearance=None,support_threads=4,color_batch=2,
             staged=False,adjoint=None):
    os.umask(0o077)
    if not folders or len(set(folders)) != len(folders):
        raise ValueError("expected distinct RGB-D sequences")
    if (kind=="none" and (weights is not None or checksum)) or (kind!="none" and (not weights or not checksum)):
        raise ValueError("provide weights and a digest exactly for a learned editor")
    if adjoint and mode not in ("guard_rgb","guard_unit"):
        raise ValueError("colour adjoint requires a protected colour mode")
    if limit < 0 or (0 < limit < 8) or cap < 0 or not .1 <= ratio <= 3.:
        raise ValueError("invalid view or group limit")
    for f in folders:
        if not all((f/p).is_file() for p in ("rgb.txt", "depth.txt")):
            raise ValueError("missing sensor manifests")
    destination.mkdir(parents=True, exist_ok=False)
    tic = time.perf_counter()
    records = []
    with ThreadPoolExecutor(1) as tracker, ThreadPoolExecutor(1) as builder:
        if staged:
            from .v8_pipeline import schedule
            jobs = schedule(folders,destination,native,threads,tracker,builder)
        else:
            jobs = [tracker.submit(prep, f, destination/f"{i:04d}", native, threads) for i, f in enumerate(folders)]
        # Host tracking starts before the GPU runtime and weights are loaded.
        import torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if mode in ("expose","guard_rgb","guard_unit"):
            from .v7_service import initialize
            initialize()
        model = None
        if kind!="none":
            from .v8_rendered import RenderedEditor
            with torch.device("meta"):
                model = RenderedEditor(kind)
            if weights.suffix == ".npz":
                from .v8_weights import load_weights
                load_weights(model, weights, checksum)
            else:
                if digest(weights) != checksum:
                    raise ValueError("unexpected model")
                model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu", mmap=True), assign=True)
            if lean:
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.bfloat16()
            model.cuda().eval()
        torch.cuda.synchronize()
        load_s = time.perf_counter()-tic
        for i, j in enumerate(jobs):
            path, data = j.result()
            dest = destination/f"{i:04d}"
            begin = time.perf_counter()
            result = infer_pair(path, dest, model, limit, cap, mode, width, lean, ratio,
                                clearance,support_threads,color_batch,adjoint)
            if lean:
                torch.cuda.empty_cache()
            assert data["writes"] == data["scheduled"] == result["frames"]
            row = dict(index=i, **data, **result, mapping_s=time.perf_counter()-begin,
                       ready_s=time.perf_counter()-tic)
            (dest/"result.json").write_text(json.dumps(row, allow_nan=False))
            records.append(row)
    summary = dict(records=records, load_s=load_s, model=checksum, kind=kind, mode=mode,
                   tracker=digest(native/"track"), seed=digest(native/"seed.so"), limit=limit, cap=cap,
                   lean=lean, ratio=ratio, clearance=digest(clearance) if clearance else "",
                   support_threads=support_threads, color_batch=color_batch,
                   staged=staged, adjoint=digest(adjoint) if adjoint else "",
                   allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    (destination/"session.json").write_text(json.dumps(summary, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--sha256", default="")
    parser.add_argument("--kind", default="joint", choices=("joint", "pool", "outer", "plain", "none"))
    parser.add_argument("--staged",action="store_true",
                        help="construct each seed while tracking later independent recordings")
    parser.add_argument("--adjoint",type=Path,help="use the CUDA colour-only transport")
    parser.add_argument("--mode", default="learned", choices=("learned","expose","guard","guard_rgb","guard_unit"))
    parser.add_argument("--clearance",type=Path)
    parser.add_argument("--support-threads",type=int,default=4)
    parser.add_argument("--color-batch",type=int,default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--width", type=int, choices=(160,640), default=640)
    parser.add_argument("--lean", action="store_true")
    parser.add_argument("--ratio", type=float, default=1.65)
    p = parser.parse_args()
    if p.mode.startswith("guard") and (not p.lean or not p.clearance or p.color_batch<=0):
        parser.error("guard modes require --lean, --clearance and a positive colour batch")
    pipeline(p.input, p.destination, p.native, p.weights, p.sha256, p.kind, p.mode,
             p.limit, p.cap, p.threads, p.width, p.lean, p.ratio,p.clearance,p.support_threads,p.color_batch,
             p.staged,p.adjoint)


if __name__ == "__main__":
    main()
