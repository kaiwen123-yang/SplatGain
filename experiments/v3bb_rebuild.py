"""Map all nine bearing controls on the earlier frozen time cuts."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import cv2
from experiments import v3ay_rebuild as study
from experiments.v3bb_profile import ROOT,OUT,METHODS,poses,seal,END

RUN=ROOT/"fields"
ARMS=METHODS
assert len(ARMS)==len(study.ARMS)==9


@contextmanager
def run():
    # Same renderer, schedule, timing, anchor and validation logic as the profiled pair study.
    with patch.multiple(study,OUT=OUT,RUN=RUN,ARMS=ARMS,METHODS=(),profile=poses,seal=seal):
        yield


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task=sys.argv[1]
    with run():
        if task in ("stage","collect","panel"):
            {"stage":study.stage,"collect":study.collect,"panel":study.panel}[task]()
        else:
            k=sys.argv[2] if sys.argv[2]=="full" else int(sys.argv[2])
            assert k in END
            with study.study():
                {"build":study.before.build,"score":study.before.score}[task](k)
