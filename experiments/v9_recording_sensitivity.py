"""Sensitivity to each recording and to pixel weighting, from the actual timed maps.

No recording is an independent site.  Pooled colour errors use all channels
before conversion to dB.  SSIM and LPIPS use the number of evaluation views.
The eight thresholds and full-run clocks are unchanged.  We do not
attribute a four-recording process time to a subset of its output.
"""
import argparse
from itertools import product
from math import isclose, log10
from experiments.v9_psnr import pooled_psnr
from statistics import mean

from experiments.v8_color_clock_check import TUM, RUNS, QUALITY, LOWER, screened
from experiments import v8_prefetch_clock_check as early, v9_clock_check as late
from experiments.v9_check import emit


def estimates(rows, pooled):
    """Yield estimates and independent descriptive checks of thin structure."""
    def count(key):
        return sum(int(row[key]) for row in rows)

    def estimate(key):
        if not pooled:
            if key in ("r3", "r7"):
                return mean(100 * int(r[key+"_hit"]) / int(r[key+"_n"]) for r in rows)
            return mean(float(r[key]) for r in rows)
        if key in ("r3", "r7"):
            return 100 * count(key+"_hit") / count(key+"_n")
        if key == "psnr":
            return pooled_psnr(count("channels"), count("sse"))
        if key in ("ssim", "lpips"):
            return sum(int(r["views"]) * float(r[key]) for r in rows) / count("views")
        if key == "edge10_pct":
            return 100 * count("edge10") / count("edge")
        assert key.endswith("_pct")
        return 100 * count(key[:-4]) / count("valid")

    return {key: estimate(key) for key in (*QUALITY, "edge10_pct", "r3", "r7")}


def comparisons():
    for version, program in (("v8", early), ("v9", late)):
        timing, scores = program.verify()
        controls = [(arm, "go") for arm in program.ARMS[1:]]
        if version == "v9":
            controls += [(arm, "original") for arm in program.ARMS[1:] if arm != "original"]
        for (arm, reference), group in product(controls, ("all", "paired", "complete")):
            required = {"all": (), "paired": (arm, reference), "complete": program.ARMS}[group]
            ids = [j for j in RUNS if screened(timing, required, j)]
            assert ids
            for omit, pooled in product(("none", *TUM), (False, True)):
                pairs = [(s, j) for s in TUM if s != omit for j in ids]
                a, b = [[scores[s, k+"_"+j] for s, j in pairs] for k in (arm, reference)]
                for u, v in zip(a, b, strict=True):
                    assert all(u[k] == v[k] for k in ("scene", "views", "channels", "valid", "edge", "r3_n", "r7_n"))
                    for r in (u, v):
                        assert isclose(float(r["psnr"]), 10 * log10(255**2 * int(r["channels"]) / int(r["sse"])),
                                       abs_tol=1.e-7)
                x, y = estimates(a, pooled), estimates(b, pooled)
                delta = {k: x[k] - y[k] for k in x}
                if omit == "none" and not pooled:
                    for k in QUALITY:
                        diff = mean(timing[arm, j][k] - timing[reference, j][k] for j in ids)
                        assert isclose(diff, delta[k], abs_tol=1.e-11)
                failed = [k for k in QUALITY if (delta[k] > 0 if k in LOWER else delta[k] < 0)]
                yield dict(phase=version, arm=arm, reference=reference, group=group, omit=omit,
                           measure="pooled" if pooled else "equal", rounds=len(ids), maps=len(pairs),
                           views_per_round=sum(int(r["views"]) for r in a)//len(ids),
                           passed=8-len(failed), failed="|".join(failed), **delta)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(comparisons())
    assert len(rows) == 450
    emit("recording_sensitivity", iter(rows), args.check)
