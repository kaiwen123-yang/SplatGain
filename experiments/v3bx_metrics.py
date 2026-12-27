"""Post-seal scanner and object-mask diagnostics. Pure geometry, no model access."""
import cv2
import numpy as np
from splatgain.v3z_edges import valid

PARTS = ("object", "ring", "background", "common_ref", "common_sensor",
         "unsupported", "single", "multiple", "conflict")


def evidence(ref, mask, K, T, depths, poses, Kmap):
    """Number of scheduled samples agreeing in depth at a projected object ray.

    Uses only the already written 160x120 samples. No z-buffer visibility oracle,
    spatial dilation, interpolation, registration of the scan or fitted tolerance.
    """
    obj = valid(ref) & mask
    rows, cols = np.nonzero(obj)
    point = np.stack((cols, rows, np.ones_like(cols)), axis=-1) @ np.linalg.inv(K).T
    point *= ref[obj, None]
    hit = np.zeros(len(point), dtype=np.int32)
    if not len(depths):
        raise ValueError("empty schedule")
    for image, pose in zip(depths, poses, strict=True):
        relative = np.linalg.solve(pose,T)
        pos = point @ relative[:3,:3].T + relative[:3,3]
        view = pos @ Kmap.T
        z = pos[:,2]
        keep = valid(z)
        uv = np.floor(view[:,:2]/np.where(keep,z,1.)[:,None]+.5).astype(np.int64)
        x,y = uv.T
        ix = np.flatnonzero(keep & (y>=0) & (y<image.shape[0]) & (x>=0) & (x<image.shape[1]))
        known = image[y[ix],x[ix]].astype("d")
        hit[ix] += valid(known) & (np.abs(known-z[ix]) <= .02)
    count = np.zeros_like(obj, dtype=np.int32)
    count[obj] = hit
    return count


def masks(ref, obj, sensor, votes):
    n = np.zeros(ref.shape, bool)
    selected = valid(ref)
    full = obj is not None
    assert (not full and votes is None) or (full and votes is not None)
    foreground = (obj & selected) if full else n
    background = (~obj & selected) if full else n
    ring = (cv2.dilate(obj.astype("uint8"), np.ones((7,7), "uint8")).astype(bool) & background) if full else n
    common = (selected & valid(sensor)) if sensor is not None else n
    conflict = common & (np.abs(sensor-ref) > .1) if sensor is not None else n
    return dict(object=foreground, background=background, ring=ring, common_ref=common, common_sensor=common,
                unsupported=foreground & (votes==0) if full else n, single=foreground & (votes==1) if full else n,
                multiple=foreground & (votes>=2) if full else n, conflict=conflict)


def changes(ref, sensor, pred, base, zones):
    if not np.isfinite(pred).all() or np.any(pred<0) or not np.isfinite(base).all() or np.any(base<0):
        raise ValueError("invalid readout")
    assert set(PARTS)==set(zones)
    values = {}
    common = {}
    for name in PARTS:
        keep = zones[name]
        target = sensor if name == "common_sensor" and sensor is not None else ref
        z = pred[keep].astype("d")
        prior = base[keep].astype("d")
        truth = target[keep].astype("d")
        gap = z-truth
        hit = z>0.
        good = hit & (np.abs(gap) <= .1)
        was = (prior>0) & (np.abs(prior-truth) <= .1)
        if name in ("common_ref","common_sensor"):
            common[name] = good.astype("i1")-was.astype("i1")
        local = dict(n=len(z), ok2=np.count_nonzero(hit & (np.abs(gap)<=.02)),
                     ok5=np.count_nonzero(hit & (np.abs(gap)<=.05)), ok10=good.sum(),
                     miss=(~hit).sum(), close=np.count_nonzero(hit & (gap<-.1)),
                     fixed=np.count_nonzero(good & ~was), lost=np.count_nonzero(~good & was))
        values.update({name+"_"+k:int(v) for k,v in local.items()})
    dr, ds = common["common_ref"], common["common_sensor"]
    values["ref_only_win"] = int(((dr==1)&(ds==-1)).sum())
    values["sensor_only_win"] = int(((dr==-1)&(ds==1)).sum())
    values["both_win"] = int(((dr==1)&(ds==1)).sum())
    values["both_loss"] = int(((dr==-1)&(ds==-1)).sum())
    return values


def masked_shape(ctx, z, obj):
    """Centers in a registered object with *both* comparison rays outside it."""
    from splatgain.v3af_shape import paired, Triples
    if obj is None:
        return 0, 0
    ids = ctx.pivots[ctx.centers]
    flat = obj.ravel()
    keep = flat[ids] & ~flat[ids-ctx.steps] & ~flat[ids+ctx.steps]
    anchors, centers = np.unique(ids[keep], return_inverse=True)
    selected = Triples(z.shape, ctx.radius, anchors, centers, ctx.steps[keep], ctx.reference[keep])
    v = paired(selected,z,relaxed=False)
    return v["centers"],v["three_shape"]


def rates(total):
    out = {}
    for name in PARTS:
        n = total[name+"_n"]
        out[name+"_n"] = n
        for metric in ("ok2","ok5","ok10","miss","close","fixed","lost"):
            k = name+"_"+metric
            out[k] = total[k]
            out[k+"_pct"] = 100*total[k]/n if n else ""
    for k in ("ref_only_win","sensor_only_win","both_win","both_loss"):
        out[k] = total[k]
    for r in (3,7):
        k = f"object_r{r}"
        n = total[k+"_count"]
        out[k+"_count"] = n
        out[k+"_hits"] = total[k+"_hits"]
        out[k+"_pct"] = 100*total[k+"_hits"]/n if n else ""
    return out
