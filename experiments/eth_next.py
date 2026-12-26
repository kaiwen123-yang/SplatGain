"""Second ETH3D panel, disjoint sequence names. Same 8k / 8k+4 clocks and file validation."""
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import sys

import cv2

from experiments import eth_input as inputs
from experiments import eth_data as data
from experiments import eth_track as motion
from experiments import eth_retry as retry
from experiments import eth_external as baseline
from experiments import eth_audit as audit
from experiments.eth_input import digest, read, publish

NEW = {"plant_3":(187,68247723,19225707),"mannequin_7":(634,221813779,92527924),
       "kidnap_1":(884,320119367,115222090),"einstein_1":(487,178381436,73551450),
       "desk_changing_1":(3931,1407393406,560742153)}
LOCAL = inputs.ROOT/"additional"
TARGET = inputs.PUB/"additional"


@contextmanager
def scope(*extras):
    with ExitStack() as resources:
        resources.enter_context(patch.dict(inputs.FILES,NEW,clear=True))
        for mod in (data,motion,baseline,retry,*extras):
            resources.enter_context(patch.multiple(mod,ROOT=LOCAL,PUB=TARGET))
        resources.enter_context(patch.object(audit,"PUB",TARGET))
        TARGET.mkdir(exist_ok=True,parents=True)
        LOCAL.mkdir(exist_ok=True,parents=True)
        yield


def acquire(s):
    if s not in NEW:
        raise ValueError("unregistered sequence")
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(inputs.acquire,[(s,part) for part in ("rgbd","mono")]))
    assert len({(x["width"],x["height"]) for x in rows})==1
    publish(TARGET,s+"_input",rows)


def verify_input(s):
    a = read(TARGET/(s+"_input.csv"))
    assert len(a)==2 and {r["part"] for r in a}=={"rgbd","mono"}
    for r in a:
        assert r["sequence"]==s and r["sha256"]==digest(inputs.path(s,r["part"]))


def run(s,phase):
    if s not in NEW:
        raise ValueError("unknown sequence")
    if phase=="acquire":
        acquire(s)
        return
    verify_input(s)
    if phase=="poses":
        motion.run(s)
    elif phase in ("known","sensor"):
        retry.run(s,phase)
        check = audit.check(s,phase)
        if check is not None:
            assert max(check["max_m"],check["max_rad"])<1.e-6
            publish(TARGET,s+"_"+phase+"_integrator",[check])
    else:
        raise ValueError("unknown step")


if __name__=="__main__":
    cv2.setNumThreads(1)
    with scope():
        run(*sys.argv[1:3])
