"""Frozen observation Grams and training-only labels for the S8-C study."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import s7_competition as door

TRAIN = range(8101, 8149)
TEST = range(8201, 8217)
ANCHORS = {"clean": 0., "plus": .05, "minus": -.05}
SCALE = .05
MASKS = (0, 1, 2, 4, 8, 5, 6, 9, 10)
COUNTS = np.array([m.bit_count() for m in MASKS])


def cases(train):
    return product(TRAIN if train else TEST, (0, 1), (0, 1), (0, 1),
                   ("clean", "plus") if train else ANCHORS)


def scene(key):
    seed, pose, missing, shifted, anchor = key
    obs, truth = door.sample(seed, pose, missing, shifted, door.HISTORY+ANCHORS[anchor])
    proposals = []
    for original in obs.proposals:
        # Each run admits either its measured centre or a broader, outward
        # variant, never both. This uses no identity or centre from the truth.
        x, y, z, sx, *rest = original
        proposals.extend((original, (x+np.copysign(.035, x), y, z, sx*1.4, *rest)))
    return replace(obs, proposals=tuple(proposals)), truth


def legal(obs):
    return MASKS[:3**(len(obs.proposals)//2)]


def evidence(obs):
    """Only the noisy current image, its frozen proposals and history enter."""
    base = door.predict(obs, door.Edit())
    residual = obs.target-base
    jac = SCALE*door.jacobian(obs, door.Edit())
    columns = np.zeros((len(base), len(MASKS)))
    for j, mask in enumerate(legal(obs)[1:], start=1):
        # One finite change for the *entire* legal mask, including overlaps.
        columns[:, j] = door.predict(obs, door.Edit(mask))-base
    Y = np.column_stack((residual, jac, columns)).reshape(2, -1, 3+len(MASKS))
    h, w = door.CAMERA.height, door.CAMERA.width
    groups = []
    for frame in Y:
        for channel in (frame[:3*h*w], frame[3*h*w:]):
            blocks = channel.reshape(h, 4, w//4, -1, Y.shape[-1]).swapaxes(0, 1)
            stack = blocks.reshape(4, -1, Y.shape[-1])
            groups.append(stack.transpose(0, 2, 1) @ stack)
    return np.concatenate(groups), len(legal(obs))


def supervision(obs, truth):
    """Offline simulator supervision. A separate pair of training cameras."""
    dx = np.array([truth.camera, -truth.shift])
    poses = (-.30, .27)
    refs = [door.view(truth.field, t) for t in poses]
    def quality(mask):
        model = door.edited(obs, door.Edit(mask, *dx))
        error, rgb = 0, 0.
        for tx, ref in zip(poses, refs):
            image = door.view(model, tx)
            miss = (image.surface_depth-ref.surface_depth).abs() > .10
            error += int((miss & (ref.surface_depth > 0)).sum())
            rgb += float((image.rgb-ref.rgb).square().mean())
        return error, rgb, mask.bit_count()
    target = min(range(len(legal(obs))), key=lambda j: quality(MASKS[j]))
    return dx/SCALE, target


def energy(obs, edit, predicted=None):
    if predicted is None:
        predicted = door.predict(obs, edit)
    diff = obs.target-predicted
    return (.5*(diff @ diff + door.RIDGE*(edit.camera**2+edit.old**2))
            + door.BIRTH_COST*edit.mask.bit_count())


def reference(obs):
    """Expensive control. Recompute the actual two-column J in each branch."""
    best, low = None, np.inf
    for mask in legal(obs):
        edit = door.Edit(mask)
        for step in range(4):
            y = door.predict(obs, edit)
            loss = energy(obs, edit, y)
            if loss < low:
                best, low = edit, loss
            if step < 3:
                J = door.jacobian(obs, edit)
                rhs = obs.target-y + J @ [edit.camera, edit.old]
                x = np.linalg.solve(J.T @ J + door.RIDGE*np.eye(2), J.T @ rhs)
                edit = door.Edit(mask, *x)
    return best


def prepare(train):
    grams, counts, dx, labels, timings = [], [], [], [], []
    for n, key in enumerate(cases(train), 1):
        obs, truth = scene(key)
        start = time.perf_counter()
        gram, count = evidence(obs)
        timings.append(1.e3*(time.perf_counter()-start))
        grams.append(gram)
        counts.append(count)
        if train:
            shift, target = supervision(obs, truth)
            dx.append(shift)
            labels.append(target)
        if n % 96 == 0:
            print("train" if train else "test", n, flush=True)
    arrays = dict(gram=np.array(grams), count=np.array(counts), evidence_ms=np.array(timings))
    if train:
        arrays.update(dx=np.array(dx), target=np.array(labels))
    return arrays


def prepare_reference():
    choices, timings = [], []
    for n, key in enumerate(cases(False), 1):
        obs, _ = scene(key)
        start = time.perf_counter()
        best = reference(obs)
        timings.append(1.e3*(time.perf_counter()-start))
        choices.append((best.mask, best.camera, best.old))
        if n % 48 == 0:
            print("reference", n, flush=True)
    return dict(choices=np.array(choices), reference_ms=np.array(timings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test", "reference"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        arrays = prepare_reference() if args.split == "reference" else prepare(args.split == "train")
        np.savez(f, **arrays)


if __name__ == "__main__":
    main()
