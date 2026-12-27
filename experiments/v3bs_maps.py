"""One set of admitted ORB matches; no extra descriptor search or extra image clock."""
from unittest.mock import patch
from contextlib import contextmanager
import os
import sys
import cv2
from experiments import v3bn_maps as previous
from experiments.v3bn_maps import DEV,read,digest,publish,system,existing

ROOT=previous.ROOT.parent/"symmetric"
OUT=previous.OUT.parent/"v3bs"
BIN=ROOT/"native/sgtrack"
HASH="c90c51859aa81237a0902f3b28c9378022053d99eb42870f554a7e9cbb306573"
PLAN={"raw":("same","off"),"symmetric":("direct","symmetric"),"forward":("direct","forward"),
      "absolute":("direct","absolute"),"partial":("direct","partial"),"reverse":("direct","reverse"),
      "wide":("direct","wide"),"four":("ray4","symmetric")}
MODES=tuple(PLAN)
PANEL=tuple((s,m) for s in DEV for m in MODES)
RUN=previous.fit


def nodes(s,m):
    return existing(s,m) if m=="raw" else ROOT/m/"external"/s


def fit(s,m):
    method,alignment=PLAN[m]
    RUN(s,m,method=method,alignment=alignment)


@contextmanager
def scope():
    with patch.multiple(previous,ROOT=ROOT,OUT=OUT,BIN=BIN,EXPECTED=HASH,MODES=MODES,
                        PANEL=PANEL,fit=fit,where=nodes):
        yield


def execute():
    with scope():
        if sys.argv[1]=="register":
            previous.register()
            summary=read(OUT/"tracks.csv")
            for s in DEV:
                block={r["mode"]:r for r in summary if r["scene"]==s}
                assert set(block)==set(PLAN)
                assert len({r["matches"] for r in block.values()})==1
                assert len({block[m]["adjusted"] for m in ("symmetric","partial","reverse","four")})==1
                assert int(block["raw"]["adjusted"])==0 and int(block["symmetric"]["adjusted"])>0
        else:
            previous.run(*sys.argv[1:])


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    execute()
