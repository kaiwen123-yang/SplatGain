"""Keep N's actor map protocols but supply the two auxiliary supervision controls."""
from experiments.v7_counter_grid import WRITES,SWITCHES,SEEDS
ACTORS=("joint","pooled","outer","both","linear","misaligned")
ARMS=("protected","candidate",*(k+"_"+v for k in ACTORS for v in WRITES),
      *("joint_test_"+v for v in SWITCHES))


def stage(j):
    assert j in SEEDS
    return f"executed_field_{j}"
