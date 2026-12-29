"""Declared cross-sequence comparisons. No learned selection from a query."""
from experiments.v7_protocol import CORE,SEEDS,ACTORS


def stage(family,j):
    if family not in ("H","I") or j not in SEEDS:
        raise ValueError("unknown transfer group")
    return f"field_{family.lower()}_{j}"


def models(family,j):
    stage(family,j)
    if j==11:
        return ACTORS[family]
    return CORE if family=="H"else (*CORE,"detached")


def experiments(family,j):
    names=["protected","candidate","analytic","analytic_direction"]
    for k in models(family,j):
        names.extend([k+"_same",k+"_primary"])
    if j==11:
        names.extend(["open","center","norigid","noold","nonew","mute","noaxis"])
    return tuple(names)
