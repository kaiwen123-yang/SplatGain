"""Measure sealed v3i arms using the unmodified v3h metric definitions."""
from argparse import ArgumentParser
from pathlib import Path
from experiments.v3h_score import run


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('root','ref','views'):
        p.add_argument(key,type=Path)
    p.add_argument('arm')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if not a.arm.replace('_','').isalnum():
        p.error('invalid score label')
    run(**vars(a),additional=(a.arm,))
