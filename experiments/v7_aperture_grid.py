"""Separate continuous actions, iterative fitting and guarded edits on the same inputs."""
from experiments.v7_protocol import SEEDS
from experiments.v7_aperture_check import NAMES

MODES=("direct","align","shared","guard","both","strict","individual")
VARIANTS=("mute","no_delete","misplace","no_tracks","uniform")
EXTRA=("camera_zero","old_only","birth_only","focused","permuted","no_rear","force_rear","write")
ARMS=("protected","candidate","geometry","geometry_strict",
       *(a+"_"+k for a in NAMES for k in MODES),*EXTRA,*VARIANTS)


def stage(seed):
    assert seed in SEEDS
    return "aperture_field_"+str(seed)
