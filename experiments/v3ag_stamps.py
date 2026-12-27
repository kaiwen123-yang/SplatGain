"""Independent decimal, nanosecond check of ETH3D SfM pose-to-image pairing."""
from decimal import Decimal
import numpy as np
from experiments.v3ag_transfer import LOCK, PUB, video_for, cohort, publish
from experiments.eth_data import references


def examine(v):
    block = v.mono.read(v.name+"/groundtruth.txt").decode("ascii")
    rows = [line.split() for line in block.splitlines() if line.strip() and not line.startswith("#")]
    def ns(stamp):
        key = Decimal(stamp)*Decimal(1000000000)
        assert key == int(key)
        return int(key)
    offsets = np.abs(np.array([ns(r[0]) for r in rows])[:, None] -
                     np.array([ns(t) for t, *_ in v.schedule])[None])
    ranked = np.sort(offsets, axis=1)
    ids = offsets.argmin(1)
    assert (np.diff(ids)>0).all() and ranked[:,0].max()<100000 and ranked[:,1].min()>100000
    mapped = v.truth()
    assert sorted(mapped) == ids.tolist()
    raw = np.asarray(rows, dtype="d")
    assert np.allclose(np.stack([mapped[i][:3,3] for i in ids]), raw[:,1:4], atol=0., rtol=0.)
    return dict(scene=v.name, frames=len(v.times), references=len(rows), missing=len(v.times)-len(rows),
                old_associations=len(references(raw,v.times)), new_associations=len(mapped),
                worst_ns=ranked[:,0].max(), min_runner_up_ns=ranked[:,1].min(),
                writes=len(set(v.writes) & set(mapped)), queries=len(set(v.queries) & set(mapped)),
                missing_writes=len(set(v.writes)-set(mapped)), missing_queries=len(set(v.queries)-set(mapped)))


if __name__ == "__main__":
    results = []
    with cohort():
        for s in LOCK:
            if s.startswith("sfm_"):
                v = video_for(s)
                try:
                    results.append(examine(v))
                finally:
                    v.close()
    print(results)
    publish(PUB, "sfm_pairing", results)
