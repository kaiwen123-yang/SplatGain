"""Check first-stage numerical drift between identically scheduled signed and fixed controls."""
from pathlib import Path
import os

import torch

from experiments.v3w_data import publish, read, digest


def check(base, pub):
    runs = read(pub/"models.csv")
    records = []
    for seed in (11, 29, 47):
        def get(kind):
            receipt, = [r for r in runs if (r["kind"], int(r["seed"])) == (kind, seed)]
            path = base/f"{kind}_{seed}/first.pt"
            assert digest(path) == receipt["stage1"]
            return torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        a, b = get("signed"), get("fixed")
        assert list(a) == list(b)
        peak = n = changed = total = 0
        for key in a:
            diff = (a[key]-b[key]).abs().double()
            peak = max(peak, diff.max().item())
            n += diff.numel()
            total += diff.square().sum().item()
            changed += int(torch.count_nonzero(diff))
        records.append(dict(seed=seed, items=n, changed=changed, max_delta=peak, rms=(total/n)**.5))
    publish(pub, "first_pass_difference", records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(Path(os.environ["BASE"])/"persistent/fit", Path(__file__).resolve().parents[1]/"results/v3aa")
