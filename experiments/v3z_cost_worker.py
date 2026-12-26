"""One timed mapping path. Reuse the published worker and change only candidate spacing."""
import sys
from pathlib import Path
from unittest.mock import patch
from experiments import v3x_clock_worker as worker

SPACING = {"photo3":("photo",3),"once4":("once",4),"photo4":("photo",4),
           "net4":("attention",4),"photo5":("photo",5)}


def run(s,name,path):
    arm,k = SPACING[name]
    fn = worker.materialize
    def spaced(data,stride,*args,**kwargs):
        assert stride==3
        return fn(data,k,*args,**kwargs)
    with patch.object(worker,"materialize",spaced):
        worker.trial(s,arm,path)


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
