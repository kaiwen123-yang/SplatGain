"""Withheld sequence transfer. Case lists, policies and scoring must be frozen before readout."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

from experiments import eth_data, eth_external, eth_retry, eth_track
from experiments.eth_audit import compare as verify_cameras
from experiments.v3ag_holdout import LOCK, PUB, ROOT, resources, verify, publish, read, digest
from experiments.v3ag_clock import RULES, BIN
from experiments.v3af_clock import PARAMS, CONFIG

LOCAL = ROOT/"replay"
LOG = ROOT/"receipts"
VIEWS = ("known", "sensor")
NATIVE = {"native4once": (4, 1, "0,1,12,1,1,1,3"), **RULES, "shared_color": RULES["extra_color"]}
COLOR_BIN = BIN.parents[1]/"consensus/native/sgmap"
COLOR_CFG = "3,2,0.40"
LEARNED = ("joint", "plain", "pool", "external")
OPTICAL = ("continuous", "discrete", *LEARNED)
SEED = 11


@contextmanager
def cohort():
    with ExitStack() as stack:
        stack.enter_context(resources())
        for mod in (eth_data, eth_external, eth_retry, eth_track):
            stack.enter_context(patch.multiple(mod, ROOT=LOCAL, PUB=LOG))
        LOG.mkdir(exist_ok=True, parents=True)
        yield


def video_for(s):
    assert s in LOCK
    verify(s)
    return eth_data.Video(s)


def track(s):
    with cohort():
        verify(s)
        eth_track.run(s)


def retain_stage(data, env, name, folder):
    schedule, meta = eth_external.stage(data, env, name, folder)
    p = folder/"config"/CONFIG
    params = json.loads(p.read_text())
    assert params["geometry_supervision_enabled"] and params["require_input_depth"]
    assert params["global_gaussian_only_iters"] == 20 and not params["keep_all_frames"]
    params["keep_all_frames"] = True
    p.write_text(json.dumps(params, indent=2))
    assert digest(p) == PARAMS
    return schedule, meta


def primary(s, mode):
    return LOCAL/mode/"external"/s


def external(s, mode):
    with cohort(), patch.object(eth_retry, "stage", retain_stage):
        verify(s)
        # The retry module preserves the exact return clock and every failed attempt.
        eth_retry.run(s, mode)
        history = read(LOG/f"{s}_{mode}_attempts.csv")
        records = []
        meta, = read(LOCAL/mode/"reports"/(s+".csv"))
        for h in history:
            folder = eth_retry.folder(mode, h["variant"])/"external"/s
            assert digest(folder/"config"/CONFIG) == PARAMS
            assert digest(folder/"goRun/run.log") == h["log"]
            audit = dict(clock_exact="", max_m="", max_rad="", keyframes="")
            assert int(h["writes"]) == int(meta["written"])
            if int(h["accepted"]):
                info, = read(folder/"verified.csv")
                matrix = verify_cameras(folder/"mav0/gt_trajectory.csv", folder/"goRun/gt_trajectory.csv-gs.csv")
                assert matrix["rows"] == int(h["integrated"]) == int(h["writes"])
                assert max(matrix["max_m"], matrix["max_rad"]) < 1.e-6
                assert int(info["keyframes"]) == matrix["rows"]
                audit = dict(clock_exact=matrix["clock_exact"], max_m=matrix["max_m"],
                             max_rad=matrix["max_rad"], keyframes=info["keyframes"])
            records.append(dict(**h, params=PARAMS, **audit))
        publish(LOG, s+"_"+mode+"_checked", records)


def native(video, mode, meta, s, label):
    grid = video.low_K
    calibration = ",".join(f"{q:.13f}" for q in (grid[0, 0], grid[1, 1], grid[0, 2], grid[1, 2]))
    d = LOCAL/mode/f"maps/{s}/{label}"
    d.mkdir(exist_ok=True, parents=True)
    target = d/"field.sg16"
    given = primary(s, mode)/"mav0"
    h, steps, config = NATIVE[label]
    binary = COLOR_BIN if label == "shared_color" else BIN
    if not (d/"run.json").exists():
        cmd = [binary, "--input", given, "--out", target, "--stride", str(h),
               "--steps", str(steps), "--visibility", config, "--intrinsics", calibration]
        if label == "shared_color":
            cmd.extend(["--consensus", COLOR_CFG])
        result = json.loads(subprocess.check_output(cmd))
        (d/"run.json").write_text(json.dumps(dict(**result, binary=digest(binary), config=config)))
    result = json.loads((d/"run.json").read_text())
    assert result["sensor"] == meta["sensor"] and result["writes"] == int(meta["written"])
    assert result["camera_csv"] == digest(given/"gt_trajectory.csv")
    assert digest(target) == result["map_id"] and result["binary"] == digest(binary)
    if label == "shared_color":
        assert result["consensus_steps"] == 3 and result["consensus_mode"] == 2
        assert abs(result["consensus_weight"]-.40) < 1.e-6
    assert result["config"] == config and (result["stride"], result["steps"]) == (h, steps)
    return dict(arm=label, model=result["map_id"], points=result["points"], bytes=target.stat().st_size,
                origin=digest(binary), slot="", variant="analytic")


def neural(video, mode, meta, s):
    import torch
    from experiments.v3ah_fit import restore
    from experiments.v3ah_examples import example
    from experiments.v3ah_eval import assignments
    from experiments.v3ae_scene import construct, analytical, close
    from splatgain.v3ah_choices import Board, choose
    from splatgain.v3x_map import sensors

    raw, ids, h = eth_data.source(video, mode)
    assert meta == h
    if len(ids) < 2:
        publish(LOG, f"{s}_{mode}_incomplete", [dict(scene=s, mode=mode, available=len(ids))])
        return []
    data = sensors(raw)
    src = construct(data)
    case = example(data, source=src)
    b = Board(**case["board"])
    fields = []
    for label in OPTICAL:
        d = LOCAL/mode/f"maps/{s}/{label}"
        weight = ""
        if label == "continuous":
            x, u, _ = analytical(src, "sequential")
        elif label == "discrete":
            x, u = choose(b)
        else:
            net, weight = restore(label, SEED)
            x, u, _ = assignments(net, b, case["features"], label)
            del net
        q = close(src, x, u.flatten(), d, dict(scene=s, writes=len(ids), sensor=h["sensor"], track=h["track"]),
                  label, steps=1)
        assert digest(d/"field.sg16") == q["map_id"] and torch.isfinite(x).all()
        fields.append(dict(arm=label, model=q["map_id"], points=q["points"], bytes=q["bytes"],
                           origin=weight, slot=q["slots_sha"], variant="source"))
    assert len({f["slot"] for f in fields}) == len({f["points"] for f in fields}) == 1
    return fields


def build(s, mode):
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.125)
    with cohort(), torch.no_grad():
        video = video_for(s)
        try:
            _, meta = eth_data.track(video, mode)
            assert int(meta["written"]) > 0
            history = read(LOG/f"{s}_{mode}_checked.csv")
            q = history[-1]
            rows = [native(video, mode, meta, s, label) for label in NATIVE]
            rows.extend(neural(video, mode, meta, s))
            if int(q["accepted"]):
                go = eth_retry.folder(mode, q["variant"])/f"external/{s}"
                field, = (go/"goRun/gs/merged").glob("*/point_cloud.ply")
                assert digest(field) == q["sha"]
                rows.append(dict(arm="go", model=q["sha"], points=q["points"], bytes=field.stat().st_size,
                                 origin=PARAMS, slot="", variant=q["variant"]))
            publish(LOG, s+"_"+mode+"_maps",
                    [dict(scene=s, mode=mode, sensor=meta["sensor"], track=meta["track"],
                          writes=meta["written"], planned=meta["scheduled"], **r) for r in rows])
        finally:
            video.close()


def artifact(r):
    s, mode, a = r["scene"], r["mode"], r["arm"]
    if a != "go":
        return LOCAL/mode/f"maps/{s}/{a}/field.sg16"
    d = eth_retry.folder(mode, r["variant"])/f"external/{s}/goRun/gs/merged"
    p, = d.glob("*/point_cloud.ply")
    return p


def panel():
    tracks, attempts, receipts = [], [], []
    with cohort():
        for s in LOCK:
            verify(s)
            tracks.extend(read(LOG/f"{s}_tracks.csv"))
            for mode in VIEWS:
                hist = read(LOG/f"{s}_{mode}_checked.csv")
                attempts.extend(hist)
                r = read(LOG/f"{s}_{mode}_maps.csv")
                expected = list(NATIVE)
                if int(r[0]["writes"]) >= 2:
                    expected.extend(OPTICAL)
                if int(hist[-1]["accepted"]):
                    expected.append("go")
                assert [q["arm"] for q in r] == expected
                for q in r:
                    assert digest(artifact(q)) == q["model"]
                assert all(len({q[k] for q in r}) == 1 for k in ("sensor", "track", "writes"))
                receipts.extend(r)
    assert len(tracks) == 12
    for key, rows in (("tracks", tracks), ("external", attempts), ("models", receipts)):
        publish(PUB, key, rows)
    print("transfer frozen", len(receipts), len(attempts), flush=True)


def evaluate(s, mode):
    import torch
    from experiments.eth_maps import draw, measured, load_go, planes, unpack, compare, metric, ssim, fill, summary
    from experiments.v3af_reference import context, counts, report
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    with cohort(), torch.inference_mode():
        video = video_for(s)
        try:
            eligible = list(eth_data.queries(video, mode))
            group = [(i, v) for i, v in eligible if v is not None]
            assert group
            model, results, fingerprint = metric(), [], sha256()
            prepared = []
            for i, (T, c, z) in group:
                fingerprint.update(np.int64(i).tobytes()+T.tobytes()+c.tobytes()+z.tobytes())
                d = z.astype("d")/5000.
                prepared.append((i, T, c, z, d, context(d)))
            items = [r for r in read(PUB/"models.csv") if r["scene"] == s and r["mode"] == mode]
            for r in items:
                path = artifact(r)
                assert digest(path) == r["model"]
                field = load_go(path) if r["arm"] == "go" else planes(torch.from_numpy(unpack(path.read_bytes())).cuda())
                assert len(field[0]) == int(r["points"])
                loc = LOCAL/mode/f"scores/{s}"/r["arm"]
                loc.mkdir(exist_ok=True, parents=True)
                rows, batch, tally = [], [], Counter()
                for i, T, c, z, d, ctx in prepared:
                    rgb, depth = draw(field, T, video.K, z.shape)
                    v = compare(measured(z), depth, depth)[0]["sg"]
                    profile = counts(d, depth, ctx, relaxed=False)
                    assert v["ok10"] == profile["ok10"]
                    tally.update(profile)
                    rows.append(dict(index=i, **v, sse=int(np.square(c.astype("i4")-rgb).sum(dtype="i8")),
                                     channels=c.size, ssim=ssim(c.astype("f")/255., rgb.astype("f")/255.)))
                    batch.append((c, rgb))
                    if len(batch) == 4:
                        fill(model, batch, rows)
                if batch:
                    fill(model, batch, rows)
                publish(loc, "views", rows)
                q = summary(rows)
                shape = {k: v for k, v in report(tally).items() if k.startswith("r")}
                results.append(dict(**r, queries=fingerprint.hexdigest(), planned_views=len(eligible),
                                   missing_ref=len(eligible)-len(group), table=digest(loc/"views.csv"), **q, **shape))
                print(s, mode, r["arm"], q["views"], q["ok10_pct"], q["ssim"], flush=True)
            assert len({r["valid"] for r in results}) == 1
            publish(LOG, s+"_"+mode+"_scores", results)
        finally:
            video.close()


def collect():
    all_rows, means, contrasts = [], [], []
    keys = ("ok2_pct","ok10_pct","edge10_pct","miss_pct","mae_cm","close_pct","psnr","ssim",
            "lpips","r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")
    for mode in VIEWS:
        for s in LOCK:
            rows = read(LOG/f"{s}_{mode}_scores.csv")
            assert all(len({r[k] for r in rows}) == 1 for k in ("valid","queries","views","sensor","track"))
            for r in rows:
                assert r["table"] == digest(LOCAL/mode/f"scores/{s}"/r["arm"]/"views.csv")
            all_rows.extend(rows)
        for arm in (*NATIVE, *OPTICAL, "go"):
            v = [r for r in all_rows if r["mode"] == mode and r["arm"] == arm]
            if not v:
                continue
            out = dict(mode=mode, arm=arm, sequences=len(v), queries=sum(int(r["views"]) for r in v))
            for k in keys:
                numbers = [float(q[k]) for q in v if q[k]]
                out[k] = mean(numbers) if numbers else ""
                out[k+"_n"] = len(numbers)
            means.append(out)
        for arm, comp in (("extra_color","go"),("coarse_color","go"),("extra_color","native4once"),
                          ("shared_color","extra_color"),("shared_color","go"),
                          ("joint","plain"),("joint","pool"),("joint","external"),
                          ("joint","discrete"),("joint","continuous"),("joint","extra_color")):
            left = {r["scene"]: r for r in all_rows if r["mode"] == mode and r["arm"] == arm}
            right = {r["scene"]: r for r in all_rows if r["mode"] == mode and r["arm"] == comp}
            for k in keys:
                d = {s: float(left[s][k])-float(right[s][k])
                     for s in LOCK if s in left and s in right and left[s][k] and right[s][k]}
                if not d:
                    continue
                sign = -1 if k in ("miss_pct","mae_cm","close_pct","lpips","r3_side_false_pct") else 1
                loo = [mean(w for j,w in d.items() if j != i) for i in d] if len(d)>1 else []
                contrasts.append(dict(mode=mode, arm=arm, control=comp, metric=k, n=len(d),
                          mean=mean(d.values()), wins=sum(sign*v > 0 for v in d.values()),
                          low_without=min(loo, default=""), high_without=max(loo, default=""),
                          **{s:d.get(s,"") for s in LOCK}))
    publish(PUB, "scores", all_rows)
    publish(PUB, "mean", means)
    publish(PUB, "contrasts", contrasts)
    print("validated", len(all_rows), "scored fields", sum(int(r["views"]) for r in all_rows), "views")


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task = sys.argv[1]
    if task in ("panel", "collect"):
        {"panel": panel, "collect": collect}[task]()
    elif task == "track":
        assert sys.argv[2] in LOCK
        track(sys.argv[2])
    else:
        assert sys.argv[2] in LOCK and sys.argv[3] in VIEWS
        {"external": external, "map": build, "score": evaluate}[task](*sys.argv[2:4])
