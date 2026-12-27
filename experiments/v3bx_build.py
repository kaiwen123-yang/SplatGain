"""Deliver independent fields from the same scanner replay and seal prior to readout."""
import json
import re
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

from experiments.v3bx_input import PANEL, SPECS, where, directory, read, publish
from experiments.v3af_clock import clock, PARAMS, CONFIG
from experiments.v3aw_clock import command, check_output, recipe
from experiments.v3ap_clock import PROGRAM, METHODS
from experiments.v3bk_maps import artifact
from experiments.v3ad_baseline import files
from experiments.eth_audit import compare
from splatgain.v3x_compact import unpack

digest = clock.digest
OUT = directory().parent/"results/v3bx"
ARMS = ("go", "compact", "au4", "plain4", "pool4", "mute4", "au3", "short4", "ah4")


def verified(s, m):
    loc = where(s, m)
    q, = read(loc/"verified.csv")
    rows, serial = files(loc/"mav0")
    assert q in read(OUT/"inputs.csv") and q["sensor"] == serial
    assert len(rows) == int(q["writes"]) == SPECS[s]*3//4
    assert q["track"] == digest(loc/"mav0/gt_trajectory.csv")
    assert q["schedule"] == digest(loc/"mav0/rgb0/data.csv")
    assert q["params"] == PARAMS == digest(loc/"config"/CONFIG)
    assert q["mapping"] == digest(loc/"config/se2.yaml") and q["config"] == digest(loc/"config/okvis2.yaml")
    return loc, q


def go(s, m, p, q):
    f = p/"stdout.log"
    loc = where(s, m)
    with patch.object(clock, "SMOOTH", directory()/m):
        if not f.is_file():
            cmd, root, env = clock.command(s, "go", p)
            assert cmd[-2] == loc/"mav0"
            with f.open("xb") as output:
                run = subprocess.run(cmd, stdout=output, stderr=output, cwd=root, env=env)
            (p/"exit").write_text(str(run.returncode))
        raw = f.read_text(errors="replace")
        pairs = [(int(a),int(b)) for a,b in re.findall(r"SG8 RETURN (\d+) (\d+)", raw)]
        expected = [int(r["#timestamp [ns]"]) for r in read(loc/"mav0/rgb0/data.csv")]
        valid = ((p/"exit").read_text() == "0" and "SG8 DROP" not in raw
                 and "GS integration failed" not in raw and "20/20" in raw
                 and "Processing complete." in raw and pairs == [(v,v) for v in expected])
        record = dict(scene=s, mode=m, writes=len(expected), integrated=len(pairs), log=digest(f),
                      exit_code=(p/"exit").read_text(), accepted=int(valid), drops=raw.count("SG8 DROP"),
                      config=q["config"], mapping=q["mapping"], params=PARAMS,
                      rows="", clock_exact="", max_m="", max_rad="", input_sha="", export_sha="")
        if valid:
            detail = compare(loc/"mav0/gt_trajectory.csv", p/"goRun/gt_trajectory.csv-gs.csv")
            record.update(detail)
            assert detail["rows"] == len(expected) and max(detail["max_m"], detail["max_rad"]) < 1.e-6
            out = clock.external(s, p)
            flag, = read(p/"verified.csv")
            assert int(flag["keyframes"]) == out["writes"] == int(q["writes"])
        else:
            out = None
        publish(p, "observed", [record])
    return out, clock.BINARY


def native(a, frame, p, q):
    if a == "compact":
        h,v,c,b = METHODS[a]
        cmd = [PROGRAM, "--input", frame, "--out", p/"field.sg16", "--stride", str(h),
               "--steps", str(v), "--visibility", c, "--consensus", b]
    else:
        cmd = command(a, frame, p/"return")
    if not (p/"stdout.log").exists():
        meta = subprocess.check_output([*cmd, "--intrinsics", q["calibration"]])
        (p/"stdout.part").write_bytes(meta)
        (p/"stdout.part").replace(p/"stdout.log")
    out = json.loads((p/"stdout.log").read_text())
    if a == "compact":
        assert out["camera_csv"] == q["track"] and out["consensus_steps"] == 3 and out["visibility_steps"] == 6
    else:
        check_output(a, out, p, q, frame)
        assert out["model"] == digest(recipe(a)[0])
    return out, digest(cmd[0])


def build(s, m, part):
    loc, q = verified(s, m)
    for a in (ARMS[:1] if part == "external" else ARMS[1:]):
        p = loc/a
        p.mkdir(exist_ok=True)
        if (p/"complete.csv").is_file():
            continue
        out, binary = go(s,m,p,q) if a == "go" else native(a,loc/"mav0",p,q)
        if out is None:
            assert a == "go" and read(p/"observed.csv")[0]["accepted"] == "0"
            continue
        assert out["map_id"] == digest(artifact(p,a)) and out["sensor"] == q["sensor"]
        assert out["writes"] == int(q["writes"])
        row = dict(scene=s, mode=m, arm=a, camera=q["track"], binary=binary, log=digest(p/"stdout.log"),
                   **{k:out[k] for k in ("writes","points","sensor","map_id","output_bytes")},
                   **{k:out.get(k, "") for k in ("pose_sha","owner","source","model","action","active","changed","shift_mm")})
        publish(p, "complete", [row])
        print(s, m, a, row["points"], flush=True)


def seal():
    models, events = [], []
    for s,m in PANEL:
        loc,q = verified(s,m)
        obs, = read(loc/"go/observed.csv")
        assert obs["log"] == digest(loc/"go/stdout.log") and obs["writes"] == q["writes"]
        events.append(obs)
        group = {}
        for a in ARMS:
            p = loc/a
            if a == "go" and obs["accepted"] == "0":
                assert not (p/"complete.csv").exists()
                continue
            r, = read(p/"complete.csv")
            assert (s,m,a) == (r["scene"],r["mode"],r["arm"])
            assert r["log"] == digest(p/"stdout.log") and r["camera"] == q["track"]
            assert r["sensor"] == q["sensor"] and r["writes"] == q["writes"]
            asset = artifact(p,a)
            assert r["map_id"] == digest(asset) and asset.stat().st_size == int(r["output_bytes"])
            if a == "go":
                assert obs["input_sha"] == r["camera"] and obs["rows"] == obs["integrated"] == r["writes"]
            else:
                assert int(r["points"]) == len(unpack(asset.read_bytes()))
                if a != "compact":
                    assert r["pose_sha"] == digest(p/"return/poses.f32")
            group[a] = r
        for key in ("owner","source","points","output_bytes"):
            assert len({group[a][key] for a in ("au4","plain4","pool4","mute4")}) == 1
        models.extend(group.values())
    assert len(models) == 144 + sum(int(r["accepted"]) for r in events) and len(events) == 18
    publish(OUT, "external", events)
    publish(OUT, "maps", models)
    print("sealed", len(models), "fields", len(events), "external attempts", flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    part, *keys = sys.argv[1:]
    if part == "seal":
        seal()
    else:
        assert part in ("native", "external") and tuple(keys) in PANEL
        build(*keys, part)
