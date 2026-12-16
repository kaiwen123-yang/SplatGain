"""Observation-only S8-C bridge packets. No query is opened by this script."""
import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments import s8_joint as joint
from splatgain.window import ACTIONS, UNITS, Choice, linearize

PREFIXES = 6
ROOMS = joint.ROOMS


def return_target(w, nominal, original, source):
    """Training label only. Express the inverse perturbation in Window's chart."""
    T = w.view.pose
    translation = T[:3, :3].T @ (nominal[:3, 3] - T[:3, 3])
    rotation = joint.so3_log(T[:3, :3].T @ nominal[:3, :3])
    # Current surface membership may differ from the originally displaced set.
    # Fit one common normal shift on surviving, currently adjustable identities.
    members = w.surface
    offset = 0.
    if members.any():
        if not np.array_equal(original.ids.numpy()[source], source):
            raise ValueError("lost original identities")
        goal = original.center.numpy()[source[members]]
        field = w.before.field
        diff = goal - field.center.numpy()[members]
        offset = np.sum(diff*field.orientation.numpy()[members, :, 2], axis=1).mean()
    return np.r_[translation, rotation, offset, 0.]/UNITS


def windows(work, room):
    """The joint.proposals prefixes, skipping the expensive branch enumeration."""
    import cv2
    from splatgain.stream import RGBDStream
    backend = joint.Tiled("cpu", blur_var=.09/16)
    items = joint.inputs(work, room)
    if len(items) < 3*PREFIXES:
        raise ValueError("not enough frames in this room")
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    for t, frame in enumerate(items[:3*PREFIXES]):
        if t % 3 == 2:
            before = copy(system.mapper)
            refpose = system.tracker.pose.copy()
        row = system.push(frame)
        if not row["committed"]:
            raise ValueError("sensor path lost")
        if t % 3 != 2:
            continue
        nominal = joint.low(frame, np.asarray(row["pose"]))
        last = joint.low(items[t-1], refpose)
        features = joint.links(items[t-1], frame, refpose)
        mid = joint.center(nominal)
        for code in range(8):
            delta, shift, missing = joint.stress(code, t+100*ROOMS.index(room))
            base, source = joint.alter(before, nominal, mid, shift, missing)
            view = replace(nominal, pose=joint.camera(nominal.pose, delta))
            w = joint.Window(base, view, last, mid, features, backend)
            frozen = joint.digest(source, w.match[0], w.match[1], w.new, w.labels, w.surface, view.pose)
            if code == 0:
                standard = int(np.flatnonzero(allowed(w))[-1])
                built = w.write(Choice(np.zeros(8), standard, 0.))[0]
                if built.fingerprint != system.mapper.fingerprint:
                    raise ValueError("standard mapping did not reproduce")
            yield items, t, code, w, frozen, nominal.pose, before.field, source


def allowed(w):
    return (ACTIONS <= np.asarray(w.visible, int)).all(axis=1)


def grouped(w):
    """Preserve the original robust pixel weights within each sensor group."""
    zero = np.zeros(8)
    residual, J = linearize(w.residual, zero, ACTIONS[0])
    legal = allowed(w)
    B = np.zeros((len(residual), len(ACTIONS)))
    for i in np.flatnonzero(legal)[1:]:
        B[:, i] = residual-w.residual(zero, ACTIONS[i])
    Y = np.column_stack((residual, J, B))
    Y = Y / np.power(1.+residual[:, None]**2, .25)
    rows = []
    start = 0
    for view in (w.current, w.previous):
        d = view.depth.astype(float)
        count = int(((d >= .12) & (d <= 8.)).sum())
        for length in (3*d.size, count, count):
            rows.append(Y[start:start+length])
            start += length
    if len(Y)-start != 2*len(w.tracks[0]):
        raise ValueError("track support mismatch")
    rows.extend((Y[start::2], Y[start+1::2]))
    return np.stack([part.T @ part for part in rows]), legal


def build(work, out):
    packets = []
    for room in ROOMS:
        for _, t, code, w, frozen, nominal, original, source in windows(work, room):
            gram, legal = grouped(w)
            dx = return_target(w, nominal, original, source)
            packets.append((room, t, code, frozen, gram, legal, dx))
        print(room, len(packets), flush=True)
    fields = ("room", "t", "code", "frozen", "gram", "legal", "dx")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez(f, **{key: np.array(col) for key, col in zip(fields, zip(*packets))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    joint.setup()
    build(args.work, args.output)
