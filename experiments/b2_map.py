"""Deploy one frozen policy. Mapping only; never opens held-out images or labels."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.b2.policy import Policy, VARIANTS, EXTENSION
from splatgain.real.mapping import State, save_json


def run(path, source, variant, models, stream):
    if stream:
        from splatgain.b2.png import StreamSequence as Reader
    else:
        from splatgain.real.sequence import Sequence as Reader
    seq = Reader(path, 4)
    # The source selector only chooses the frozen opposite-scene checkpoint.
    policy = Policy(variant, models, "vista" if source == "bonn" else "bonn")
    old = State.empty()
    records = []
    for r in seq.maps:
        tic = perf_counter()
        frame = seq._read(r, False)
        old = policy.update(old, frame)
        ms = 1000*(perf_counter()-tic)
        records.append(dict(id=frame.uid, used_model=policy.used_model,
                            peak_ids=policy.last_ids.tolist(), pool=policy.last_pool,
                            base=policy.last_base, n=len(old.points), read_update_ms=ms))
    return old, dict(name=seq.name, source=source if policy.params is not None else None,
                     policy=variant, stream=stream, sequence_hash=seq.sha,
                     events=records, final=old.fingerprint)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("sequence", type=Path)
    p.add_argument("--variant", choices=VARIANTS+EXTENSION, required=True)
    p.add_argument("--models", type=Path, default=ROOT/"results/b2/models")
    p.add_argument("--trained-on", choices=("bonn", "vista"), required=True,
                   help="Choose development weights. Ignored by non-learned policies.")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output directory")
    state, info = run(a.sequence, a.trained_on, a.variant, a.models, a.stream)
    a.out.mkdir(parents=True, exist_ok=False)
    save_json(a.out/"run.json", info)
    np.savez(a.out/"final.npz", points=state.points, velocity=state.velocity)
    print(info["name"], a.variant, "points", len(state.points), info["final"])


if __name__ == "__main__":
    main()
