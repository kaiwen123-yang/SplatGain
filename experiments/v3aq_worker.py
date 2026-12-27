"""Build one camera-ready map, including checkpoint loading, with no evaluation split in scope."""
import argparse
import json
from pathlib import Path
import time

import cv2
import torch
from experiments.v3aq_delivery import (ingest, sensors, construct, example, Board, finish, decide,
                                        version, tensor_id, digest, OPTICS, LIB, COLOR, PROFILE)
from experiments.v3ah_fit import params_hash
from splatgain.v3ah_choices import Revision


def load(checkpoint, device, kind):
    state = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")
    if state["kind"] != kind or state["code"] != version() or state["seed"] != 11:
        raise ValueError("unregistered checkpoint")
    net = Revision(state["width"], kind)
    net.load_state_dict(state["model"])
    frozen = params_hash(net)
    return net.to(device).eval(), frozen


@torch.no_grad()
def build(folder, output, kind, model):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    start = time.monotonic()
    raw, meta = ingest(folder)
    net, sha = (None, "") if model is None else load(model, "cuda", kind)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    src = construct(sensors(raw))
    group = example(src.data, source=src)
    b = Board(**group["board"])
    torch.cuda.synchronize()
    prepared = time.monotonic()
    x, u = decide(src, b, group["features"], kind, net)
    torch.cuda.synchronize()
    decided = time.monotonic()
    field = finish(src, x, u, raw, output)
    assert digest(output/"field.sg16") == field["map_id"]
    torch.cuda.synchronize()
    closed = time.monotonic()
    return dict(**meta, **field, kind=kind, checkpoint=sha, profile=PROFILE, color=COLOR,
                features=tensor_id(group["features"]), kernel=digest(LIB), load_s=loaded-start,
                factor_s=prepared-loaded, decide_s=decided-prepared, last_s=closed-decided,
                prepared_s=closed-start, torch_peak_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--policy", choices=("joint", "plain", "sequential", "base"), required=True)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if (args.policy in ("joint", "plain")) != (args.checkpoint is not None):
        raise ValueError("supply a checkpoint for the learned policies only")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    print(json.dumps(build(args.input, args.out, args.policy, args.checkpoint), allow_nan=False))
