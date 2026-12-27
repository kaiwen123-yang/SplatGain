"""Additional ETH3D sequences. Verify archives on the server without opening a query for scoring."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import os
import sys
import cv2

from experiments import eth_input as inputs
from experiments.eth_input import publish, read, digest

# Official mono+depth file lengths and frame counts checked before opening the sequences.
LOCK = {
    "sfm_lab_room_1": (263, 92923521, 35734616),
    "sfm_bench": (660, 264795517, 88025883),
    "plant_scene_2": (722, 241373841, 114249517),
    "sofa_shake": (500, 175972654, 73026444),
    "table_4": (1016, 373166621, 156612294),
    "mannequin_face_1": (421, 146063037, 49632077),
}
ROOT = Path(os.environ["SG_RUN"])/"eth_frozen"
PUB = Path(os.environ["SG_RUN"])/"results/v3ag/transfer"
SOURCE = ROOT/"source"


@contextmanager
def resources():
    with patch.dict(inputs.FILES, LOCK, clear=True), patch.object(inputs, "INPUT", SOURCE):
        yield


def acquire(s):
    assert s in LOCK
    cv2.setNumThreads(1)
    PUB.mkdir(exist_ok=True, parents=True)
    SOURCE.mkdir(exist_ok=True, parents=True)
    with resources():
        rows = [inputs.acquire((s, part)) for part in ("mono", "rgbd")]
        assert len({(r["width"], r["height"]) for r in rows}) == 1
    publish(ROOT, s, rows)


def verify(s):
    rows = read(ROOT/(s+".csv"))
    assert len(rows) == 2 and [r["part"] for r in rows] == ["mono", "rgbd"]
    with resources():
        for r in rows:
            assert r["sequence"] == s and r["sha256"] == digest(inputs.path(s, r["part"]))
    return rows


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "verify":
        publish(PUB, "inputs", [r for s in LOCK for r in verify(s)])
    else:
        acquire(sys.argv[1])
