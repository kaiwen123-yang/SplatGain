"""Check the published v3ah trace from first principles using the standard library."""
from pathlib import Path
import csv
import gzip
from hashlib import sha256
import io
import json
import math
import random
from statistics import mean
import sys

KINDS = ("joint", "plain", "pool", "external")
SEEDS = (11, 29, 47)
KEYS = ("loss", "future", "inner", "good10", "good02", "coverage", "rgb", "entropy", "feedback")


def rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf8"))))


def audit(root):
    data = (root/"examples.csv").read_bytes()
    examples, runs = rows(data), rows((root/"models.csv").read_bytes())
    assert len(examples) == 144 and len(runs) == 12
    assert len({r["features"] for r in examples}) == 144
    assert {r["scene"] for r in examples} == {"2_xyz", "2_desk", "3_long_office_household"}
    for s in set(r["scene"] for r in examples):
        records = [r for r in examples if r["scene"] == s]
        assert [int(r["example"]) for r in records] == list(range(48))
        assert all(int(r["first"])+23 < int(r["writes"]) for r in records)
        assert all((int(r["visible"]), int(r["targets"]), int(r["dimension"])) == (12,6,70)
                   for r in records)
    assert len({r["code"] for r in runs}) == 1
    assert len({r["final"] for r in runs}) == len({r["checkpoint"] for r in runs}) == 12
    values = {(kind, epoch): [] for kind in KINDS for epoch in range(3)}
    for seed in SEEDS:
        order = []
        for epoch, t in enumerate([1.,.65,.4]):
            seq = list(range(144))
            random.Random(seed+epoch*10000).shuffle(seq)
            order.extend((epoch,t,i) for i in seq)
        batch = [r for r in runs if int(r["seed"]) == seed]
        assert len({r["initial"] for r in batch}) == 1 and {r["kind"] for r in batch} == set(KINDS)
        for r in batch:
            assert r["order"] == sha256(json.dumps(order).encode()).hexdigest()
            assert r["inputs"] == sha256(data).hexdigest()
            assert (int(r["steps"]), int(r["parameters"]), int(r["dimension"])) == (432,42624786,70)
            raw = gzip.decompress((root/"curves"/f"{r['kind']}_{seed}.csv.gz").read_bytes())
            assert sha256(raw).hexdigest() == r["curve"]
            for count, (m, (epoch, temp, idx)) in enumerate(zip(rows(raw), order, strict=True), 1):
                assert [int(m["step"]), int(m["epoch"]), float(m["temperature"])] == [count, epoch, temp]
                assert (m["scene"],m["example"]) == (examples[idx]["scene"],examples[idx]["example"])
                assert all(math.isfinite(float(v)) for k,v in m.items() if k!="scene")
                assert math.isclose((float(m["inner"])+float(m["future"]))/2,
                                    float(m["good10"]), abs_tol=2.e-7)
                values[r["kind"], epoch].append(m)
    return [dict(kind=kind, epoch=j+1, windows=len(group),
                 **{k:round(mean(float(m[k]) for m in group), 8) for k in KEYS})
            for (kind,j),group in values.items()]


if __name__ == "__main__":
    assert __debug__
    result = audit(Path(sys.argv[1] if len(sys.argv)>1 else "results/v3ah"))
    out = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(result)
