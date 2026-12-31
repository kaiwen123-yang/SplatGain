"""A post-hoc bound for choosing whole delivered maps. Never reads a query image."""
import argparse
from itertools import product
from math import isfinite

from experiments.v8_cost_check import TUM
from experiments.v9_check import emit
from experiments import v8_prefetch_clock_check as first, v9_clock_check as second
from experiments import v9_clip_check as clips, v9_series_check as series


def sources():
    # The two main timing experiments only recorded the original expected depth.
    for name, module in (("prefetch", first), ("clock", second)):
        _, scores = module.verify()
        for s, j, k in product(TUM, module.RUNS, module.ARMS):
            yield name, "expected", s, j, k, scores[s, k+"_"+j]
    for name in ("clip", "shared_clip", "series"):
        _, scores = series.verify() if name == "series" else clips.verify(name)
        for (s, k, j, m), row in scores.items():
            yield name, m, s, j, k, row


def interval(values, lower):
    """Return best self result, worst external result, and signed minimum deficit."""
    ours, external = values
    assert ours and external and all(isfinite(x) for x in (*ours, *external))
    if lower:
        a, b = min(ours), max(external)
        return a, b, a-b
    a, b = max(ours), min(external)
    return a, b, b-a


def limits(raw):
    keyset = {v[:5] for v in raw}
    assert len(keyset) == len(raw) == 544
    for m, s in product(clips.READS, TUM):
        rows = [(n, j, k, v) for n, b, site, j, k, v in raw if b == m and s == site]
        expected = m == "expected"
        assert len(rows) == (116 if expected else 20)
        for key in ("views", "valid", "edge", "r3_n", "r7_n"):
            assert len({v[key] for _, _, _, v in rows}) == 1
        valid = int(rows[0][-1]["valid"])
        assert all(int(v["valid"]) == sum(int(v[k]) for k in ("ok10", "close", "miss", "distant"))
                   for _, _, _, v in rows)
        for group in ("all", *sorted({n for n, _, _, _ in rows})):
            selected = [(n, j, k, v) for n, j, k, v in rows if group == "all" or n == group]
            go = {(n, j): v for n, j, k, v in selected if k == "go"}
            ours = [(n, j, v) for n, j, k, v in selected if k != "go"]
            assert len(go) + len(ours) == len(selected)
            assert set(go) == {(n, j) for n, j, _ in ours}
            if group == "all":
                assert (len(ours), len(go)) == ((94, 22) if expected else (14, 6))
            reachable = sum(any(all(clips.tests(v, ref)) for n, j, v in ours if (n, j) == pair)
                            for pair, ref in go.items())
            for key in (*clips.KEYS, "close_count", "r3", "r7"):
                def value(v):
                    if key == "close_count":
                        return int(v["close"])
                    return clips.value(v, key)
                lower = key in clips.LOWER or key == "close_count"
                left = [value(v) for _, _, v in ours]
                right = [value(v) for v in go.values()]
                a, b, gap = interval((left, right), lower)
                sign = 1 if lower else -1
                paired = min(sign*(value(v)-value(go[n, j])) for n, j, v in ours)
                assert paired >= gap
                yield dict(reader=m, scene=s, subset=group, metric=key, lower=int(lower),
                           valid=valid, candidates=len(ours), controls=len(go), reachable=reachable,
                           best=a, weakest_control=b, gap=gap, matched_gap=paired)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    rows = list(limits(list(sources())))
    assert len(rows) == 440
    emit("selection_limit", iter(rows), opts.check)
