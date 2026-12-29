"""No held objects. Fixed raw acquisition, three baselines and matched exposure counts."""
from experiments.v7_protocol import SEEDS

ACTORS=("L_joint","L_pooled","L_outer","M_joint","M_pooled","M_scrambled","M_detached","M_none")
ARMS=("anchor","initial","upper",*(k+"_"+v for k in ACTORS for v in ("empty","full","safe")))


def stage(j):
    assert j in SEEDS
    return f"measured_route_{j}"
