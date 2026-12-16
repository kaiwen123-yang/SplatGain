"""TUM RGB-D sensor pairing. No access to motion-capture poses in the loader."""
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import numpy as np

# TUM file_formats recommends ROS defaults on the pre-registered PNGs.
K = np.array([[525.,0.,319.5],[0.,525.,239.5],[0.,0.,1.]])


def timestamps(path, fields):
    rows = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        cols = line.partition("#")[0].split()
        if not cols:
            continue
        time = float(cols[0])
        if len(cols)!=fields+1 or not np.isfinite(time) or time in rows:
            raise ValueError(f"invalid or duplicate stamp in {path}")
        rows[time] = cols[1:]
    if not rows:
        raise ValueError("empty sequence")
    return rows


def associate(first, second, tolerance=.02):
    """Offline TUM association. Greedy by absolute time error, one match per stamp."""
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError("positive tolerance required")
    right = sorted(second)
    candidates = []
    for t in first:
        lo = bisect_left(right,t-tolerance)
        hi = bisect_right(right,t+tolerance)
        candidates.extend((abs(t-u),t,u) for u in right[lo:hi] if abs(t-u)<tolerance)
    matches, used = {}, set()
    for _,t,u in sorted(candidates):
        if t not in matches and u not in used:
            matches[t] = u
            used.add(u)
    return dict(sorted(matches.items()))


def pairs(root):
    root = Path(root)
    rgb = timestamps(root/"rgb.txt",1)
    depth = timestamps(root/"depth.txt",1)
    matched = associate(rgb,depth)
    if not matched:
        raise ValueError("no synchronized RGB-D pair")
    packets = []
    files = set()
    for i,(t,d) in enumerate(matched.items()):
        for name in (rgb[t][0],depth[d][0]):
            p = (root/name).resolve()
            if not p.is_relative_to(root.resolve()) or p in files:
                raise ValueError("unsafe path or repeated asset")
            files.add(p)
        line = dict(id=str(i),timestamp=t,K=K.tolist(),rgb=rgb[t][0],depth=depth[d][0],depth_scale=5000)
        packets.append((t,d,json.dumps(line)))
    return packets, dict(rgb=len(rgb),depth=len(depth),pairs=len(matched),
                         max_offset_ms=1000*max(abs(t-d) for t,d in matched.items()))


def role(i, holdout):
    if holdout not in (0,40):
        raise ValueError("use all pairs or hold out every 40th")
    return "query" if holdout and (i+1)%holdout==0 else "sensor"


def reference_rows(root):
    """Exclude all occurrences of a repeated mocap stamp. Keep sensor parsing strict."""
    path = Path(root)/"groundtruth.txt"
    rows, repeated = {}, {}
    for n, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        cols = line.partition("#")[0].split()
        if not cols:
            continue
        t = float(cols[0])
        if len(cols) != 8 or not np.isfinite(t):
            raise ValueError("malformed reference row")
        if t in rows:
            repeated.setdefault(t, [rows[t]]).append((n, cols[1:]))
        else:
            rows[t] = (n, cols[1:])
    valid = {t: row for t, (_, row) in rows.items() if t not in repeated}
    if not valid:
        raise ValueError("empty unambiguous reference")
    return valid, repeated


def poses(root, times):
    """Only for scoring already sealed poses, or the separately named supplied track."""
    from scipy.spatial.transform import Rotation
    truth, _ = reference_rows(root)
    out = {}
    for t,u in associate(times,truth).items():
        data = np.asarray(truth[u],float)
        if not np.isfinite(data).all():
            raise ValueError("invalid reference")
        mat = np.eye(4)
        mat[:3,:3] = Rotation.from_quat(data[3:]).as_matrix()
        mat[:3,3] = data[:3]
        out[t] = mat
    return out


def verify_track(packets, trace):
    expected = [(i,t,d) for i,(t,d,_) in enumerate(packets) if role(i,40)=="sensor"]
    actual = [(int(r["index"]),float(r["rgb_time"]),float(r["depth_time"])) for r in trace]
    if actual!=expected:
        raise ValueError("need the same TUM sequence without every 40th view")
    return {int(r["index"]):np.array(json.loads(r["T_wc"])) for r in trace if r["T_wc"]}
