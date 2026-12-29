"""Frozen development outputs for N. Compare direct writes, spatial counterexamples and feedback switches."""
ACTORS=("joint","pooled","outer","both","scrambled","passive")
SEEDS=(11,29,47)
SWITCHES=("mute","ungated","common","shuffle","noold","nobirth","nopose")
WRITES=("direct","empty","flex","swapped","calibrated","guard")
ARMS=("protected","candidate",*(actor+"_"+w for actor in ACTORS for w in WRITES),
      *("joint_test_"+v for v in SWITCHES))


def stage(j):
    assert j in SEEDS
    return f"counter_field_{j}"
