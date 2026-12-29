"""Compare the *same* contour repair on different providers. Do not select an engine per scene."""
from experiments.v7_counter_grid import SEEDS

N=("joint","pooled","outer","both","scrambled","passive")
O=("joint","pooled","outer","both","linear","misaligned")
STEPS=("source","open","filled","fit","finish")


def providers(tag):
    family,number=tag.split("_")
    j=int(number)
    assert family in ("N","O")and j in SEEDS
    name="counter"if family=="N"else "executed"
    base=f"{name}_field_{j}"
    controls={k:(base,k+"_flex")for k in (N if family=="N"else O)}
    if tag=="N_11":
        controls={"analytic":("sculpt_field","candidate"),"M":("sculpt_field","network"),
                  "M_pool":("interaction_field_11","pooled_direct"),
                  "L_outer":("observed_field_11","outer_direct"),**controls}
    return controls


def stage(tag):
    providers(tag)
    return "common_"+tag.lower()


def arms(tag):
    return ("protected","candidate",*(k+"__"+a for k in providers(tag)for a in STEPS))
