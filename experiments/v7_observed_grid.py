"""Real-camera readout grid, disjoint from the held group."""
from experiments.v7_protocol import SEEDS
from experiments.v7_observed_check import ACTORS

CONTROLS=("mute","misplace","no_pose","no_tracks","no_image","uniform")
MODES=("direct","shared","calibrated","guard")
EXTRAS=("geometry","static","relative","alignment","peaks","births","registration","strict","fitted")
ARMS=("protected","candidate",*(a+"_"+m for a in ACTORS for m in MODES),*EXTRAS,*CONTROLS)


def stage(j):
    assert j in SEEDS
    return f"observed_field_{j}"
