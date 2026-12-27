"""Apply the appearance control before serialization, including every extra pass in the clock."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import os
import sys

from experiments import v3ag_clock as bench
from experiments.v3h_stream_report import read, publish
from experiments.v3h_render import digest

ROOT = Path(os.environ["SG_RUN"])
PROGRAM = ROOT/"consensus/native/sgmap"
DENSE = bench.RULES["extra_color"]
CONTROL = bench.RULES["coarse_color"]
CONF = "3,2,0.40"
METHODS = {"dense": DENSE, "shared": (*DENSE, CONF),
           "repeated": (*DENSE, "3,2,0"), "compact": (*CONTROL, CONF),
           "replace": (DENSE[0], 0, DENSE[2], CONF)}
ORDER = ("shared", "go", "replace", "repeated", "compact", "dense")


@contextmanager
def clocks(batch):
    assert batch in ("interleaved", "repeat")
    folder = ROOT/"results/v3ap"/batch
    dest = ROOT/"native_clock"/batch
    with patch.multiple(bench, RULES=METHODS, ORDER=ORDER, BIN=PROGRAM, STORE=dest, OUT=folder):
        yield folder, dest


def recheck(mode, batch):
    from experiments.v3ag_maps import signatures
    import numpy as np
    from splatgain.v3x_compact import unpack
    with clocks(batch) as (out, store):
        rows = read(out/f"{mode}_scores.csv")
        assert len(rows) == 72
        checks = []
        for scene in bench.DEV:
            for rep in range(3):
                d = store/mode/f"r{rep}"/scene
                chosen = {r["arm"]: r for r in rows if r["scene"] == scene and int(r["rep"]) == rep}
                assert set(chosen) == set(ORDER)
                original = d/"dense"/"field.sg16"
                baseline = unpack(original.read_bytes())
                for name in ("shared", "replace", "repeated"):
                    p = d/name/"field.sg16"
                    assert digest(p) == chosen[name]["map_id"]
                    g = unpack(p.read_bytes())
                    delta = np.linalg.norm(baseline[:, :3]-g[:, :3], axis=1)
                    checks.append(dict(scene=scene, rep=rep, arm=name, points=len(g),
                         center_same=int(np.array_equal(baseline[:, :3], g[:, :3])),
                         geometry_same=int(np.array_equal(baseline[:, :11], g[:, :11])),
                         max_um=1.e6*float(delta.max()), mean_um=1.e6*float(delta.mean()),
                         changed_colors=int((baseline[:, 11:] != g[:, 11:]).any(1).sum()),
                         depth_delta_pp=float(chosen[name]["ok10_pct"])-float(chosen["dense"]["ok10_pct"])))
        publish(out, mode+"_geometry", checks)


if __name__ == "__main__":
    assert __debug__
    command, mode, batch = sys.argv[1:4]
    assert mode in bench.TRACKS and command in ("run", "score")
    with clocks(batch):
        if command == "run":
            bench.run(mode)
        else:
            bench.check(mode)
    if command == "score":
        recheck(mode, batch)
