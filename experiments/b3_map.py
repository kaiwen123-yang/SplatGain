"""Online B3 deployment. No labels, query images or learning runtime required."""
import argparse
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.real.mapping import State, save_json
from splatgain.b3.policy import Policy, B3, BASELINES, SOURCE


def run(sequence, variant, source, models, stream):
    if stream:
        from splatgain.b2.png import StreamSequence as Reader
    else:
        from splatgain.real.sequence import Sequence as Reader
    seq = Reader(sequence, 4)
    policy = Policy(variant, models, "vista" if source == "bonn" else "bonn")
    state = State.empty()
    rows = []
    for record in seq.maps:
        start = perf_counter()
        frame = seq._read(record, False)
        state = policy.update(state, frame)
        rows.append(dict(frame=frame.uid, read_update_ms=1000*(perf_counter()-start),
                         kept=policy.last_ids.tolist(), base=policy.last_base, pool=policy.last_pool,
                         used_model=policy.used_model, points=len(state.points), after=state.fingerprint))
    return state, dict(name=seq.name, sequence_hash=seq.sha, variant=variant, stream=stream,
                       trained_on=source if policy.params is not None else None, committed=rows,
                       final=state.fingerprint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence",type=Path)
    p.add_argument("--trained-on",required=True,choices=("bonn","vista"))
    p.add_argument("--variant",choices=B3+BASELINES,default="b3_risk")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--models",type=Path,default=ROOT/"results/b3/models")
    p.add_argument("--stream",action="store_true")
    p.add_argument("--check",choices=tuple(SOURCE),help="verify each event against a published scene")
    a=p.parse_args()
    if a.out.exists():
        p.error("choose a fresh output path")
    state,report = run(a.sequence,a.variant,a.trained_on,a.models,a.stream)
    if a.check:
        import json
        expected = json.loads((ROOT/"results/b3/quality.json").read_text(encoding="utf8"))[a.check][a.variant]
        if report["trained_on"] and report["trained_on"] != SOURCE[a.check]:
            raise ValueError("wrong source for published protocol")
        for row, ref in zip(report["committed"],expected["committed"],strict=True):
            if any(row[k] != ref[k] for k in ("after","kept","base","pool","used_model")):
                raise ValueError(f"Event mismatch at {row['frame']}")
        if state.fingerprint != expected["final"]:
            raise ValueError("Final map differs")
    a.out.mkdir(parents=True)
    save_json(a.out/"run.json",report)
    np.savez(a.out/"final.npz", points=state.points, velocity=state.velocity)
    print(report["name"],len(report["committed"]),len(state.points),report["final"])


if __name__ == "__main__":
    main()
