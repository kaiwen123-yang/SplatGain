"""Compares against already matched L weights, with no new inputs or updated budgets."""
from experiments.v7_protocol import SEEDS
from experiments.v7_observed_grid import ACTORS as SIMPLE

ACTORS=("joint","pooled","scrambled","detached")
ACTIONS=("direct","calibrated","guard")
SWITCHES=("none","scrambled","camera","old","mute","uniform")
ARMS=("protected","candidate",*(k+"_"+a for k in ACTORS for a in ACTIONS),
      *("joint_test_"+tag for tag in SWITCHES))
assert len(ARMS)==len(set(ARMS))==20


def stage(j):
    assert j in SEEDS
    return f"interaction_field_{j}"
