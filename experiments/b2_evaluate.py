"""Frozen B1 event interventions AND fresh continuous mapping. Evaluation is offline."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b2.policy import Policy, VARIANTS, EXTENSION
from splatgain.real.mapping import State, Config, optimize
from splatgain.real.metrics import aggregate_views, evaluate_view
from splatgain.real.replay import Replay
from splatgain.real.verify import load, check


def render(r, state):
    return [r.renderer(state.points, q.K, q.pose, q.size)[0] for q in r.queries]


def compare(r, before, after, per_view=None):
    tables = {}
    for cm in (10, 5):
        views = [
            evaluate_view(a[...,4], b[...,4], q.depth, a[...,:3], b[...,:3],
                          q.rgb, q.mask, tol=cm/100.)
            for q, a, b in zip(r.queries, before, after, strict=True)]
        pooled = aggregate_views(views)
        if per_view is not None:
            per_view[str(cm)] = [v["regions"]["full"]["transitions"] for v in views]
        tables[str(cm)] = pooled["regions"]
    return tables


def frozen_counts(r, old_images, state):
    # Exactly the full threshold depth convention. No RGB score needed for interventions.
    new_images = render(r, state)
    gain, harm, support = 0, 0, 0
    for old, new, q in zip(old_images, new_images, r.queries, strict=True):
        z = q.depth.astype(float)
        valid = (z > 0) & np.isfinite(z)
        a, b = [valid & (img[...,4] >= z-.10) & (img[...,4] <= z+.10) for img in (old, new)]
        support += int(valid.sum())
        gain += int((~a & b).sum())
        harm += int((a & ~b).sum())
    return dict(recovered=gain, damaged=harm, net=gain-harm, valid=support)


def evaluate(root, scene, models, variants, *, factory=Policy, view_details=False):
    src = root/scene
    r = Replay(src/"sequence.json", src/"tx02", "cuda")
    reference = load(src/"report02.json" if scene not in ("bonn","vista") else
                     ROOT/f"results/real_v1/{scene}_report.json.gz")
    check(r.meta["config"] == vars(Config()), "config mismatch")
    check(reference["query_hashes"] == {q.uid: q.fingerprint for q in r.queries}, "drift")
    policies = {mode: factory(mode, models, scene) for mode in variants}
    final = render(r, r.final)
    results = {}
    for name, policy in policies.items():
        state = State.empty()
        decisions = []
        for i, frame in enumerate(r.frames):
            state = policy.update(state, frame)
            if name in ("b1", "fast_b1", "tiled_b1"):
                check(state.fingerprint == r.records[i]["after"], "B1 drift")
            decisions.append(dict(event=i, kept=policy.last_ids.tolist(), base=policy.last_base,
                                  pool=policy.last_pool, after=state.fingerprint,
                                  used_model=policy.used_model))
        views = {} if view_details else None
        results[name] = dict(points=len(state.points), final=state.fingerprint, committed=decisions,
                             end=compare(r, final, render(r, state), views), frozen=[])
        if view_details:
            results[name]["per_view"] = views
        row = results[name]["end"]["10"]["full"]
        print(scene, name, len(state.points), row["net_count"], row["new"]["correct_rate"],
              row["new"]["psnr_db"], state.fingerprint[:8], flush=True)
    # This path never feeds into the continuous runner.
    for i, frame in enumerate(r.frames):
        old, a = r.read(i)
        if not len(a["extra"]):
            continue
        pred, _ = r.mapper(old.points, frame.K, frame.pose, frame.size)
        base = old.add(a["base"])
        no_action = optimize(base, frame, r.cfg, r.mapper)
        comparator = render(r, no_action)
        cache = {}
        for name, policy in policies.items():
            keep, points = policy.select_points(frame, a, pred)
            key = tuple(keep)
            if key not in cache:
                new = optimize(base.add(points), frame, r.cfg, policy.render)
                cache[key] = frozen_counts(r, comparator, new)
            if name in ("b1", "fast_b1", "tiled_b1"):
                ref = reference["events"][i]["scores"]["paired"]["10cm"]["regions"]["full"]
                check(cache[key]["recovered"] == ref["gain_count"] and
                      cache[key]["damaged"] == ref["harm_count"], "frozen B1 drift")
            results[name]["frozen"].append(dict(event=i, kept=keep.tolist(), **cache[key]))
    for method in results.values():
        rows = method["frozen"]
        totals = {k: sum(x[k] for x in rows) for k in ("net", "damaged", "recovered", "valid")}
        method["frozen_summary"] = dict(**totals, net_pp=100*totals["net"]/totals["valid"],
                                        negative=sum(x["net"] < 0 for x in rows))
    return results


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/real"))
    p.add_argument("--models", type=Path, default=Path("results/b2/models"))
    p.add_argument("--scenes", nargs="+", default=["bonn","vista"], choices=("bonn","vista","vista_new"))
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS + EXTENSION)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output path.")
    start = time.perf_counter()
    data = {k: evaluate(a.root,k,a.models,a.variants) for k in a.scenes}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(data, f, separators=(",",":"), allow_nan=False)
        f.write("\n")
    print("Evaluation seconds", time.perf_counter()-start)
