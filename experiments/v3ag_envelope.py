"""Development-only tradeoffs. Do not label the best row a held-out prediction."""
import sys
from experiments.v3ag_maps import RUN, OUT, DEV, native, validate_panel, score, collect

ROOT = RUN/"envelope"
# Width and range noise have different effects. Cross them, then compare with frozen actions.
ARMS = {f"s{h}_w{w}_b{b}": (h, 1, f"6,1,12,1,{w/100},{b},3")
        for h, widths in ((3, (145, 165, 185)), (4, (115, 125, 135)))
        for w in widths for b in (1, 2, 3)}
ARMS.update({
    "same_steps": (3, 1, "6,1,12,1,1.65,2,0"),
    "same_peak": (3, 1, "6,1,12,1,1.65,2,2"),
    "same_width": (3, 1, "6,1,12,1,1.65,2,1"),
    "same_no_depth": (3, 1, "6,0,12,1,1.65,2,3"),
    "same_no_rgb": (3, 1, "6,1,0,1,1.65,2,3"),
    "extra_color": (3, 3, "6,1,12,1,1.65,2,3"),
    "more_profile": (3, 1, "10,1,12,1,1.65,2,3"),
    "less_profile": (3, 1, "3,1,12,1,1.65,2,3"),
    "coarse_color": (4, 3, "6,1,12,1,1.25,2,3"),
    "coarse_long": (4, 1, "10,1,12,1,1.25,2,3"),
    "coarse_rgb": (4, 1, "8,1,36,1,1.25,2,3"),
    "dense_rgb": (3, 1, "8,1,36,1,1.65,2,3"),
})


def build(s):
    for a, spec in ARMS.items():
        native(s, a, spec, ROOT/s/a)
    validate_panel(s, ARMS, ROOT/s)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "collect":
        collect(ROOT, OUT, ARMS, "envelope_")
    else:
        assert sys.argv[2] in DEV
        if sys.argv[1] == "score":
            score(sys.argv[2], ROOT)
        else:
            assert sys.argv[1] == "build"
            build(sys.argv[2])
