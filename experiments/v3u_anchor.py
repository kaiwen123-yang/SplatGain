"""GPU rescore and bit-level equality with DDD."""
from experiments import v3t_eval
from experiments.v3h_stream_report import publish
from pathlib import Path
import os
if __name__=='__main__':
    os.chdir(v3t_eval.DATA)
    v3t_eval.JOBS=[('anchor',0)]
    v3t_eval.run(0,1)
    rows=[]
    for s in v3t_eval.SCENES:
        m,=v3t_eval.read(v3t_eval.DATA/f'scores/{s}/anchor_0/summary.csv')
        rows.append({k:m[k] for k in ('scene','track','queries','map_sha','planned','views','valid','writes')})
    publish(Path(__file__).resolve().parents[1]/'results/v3u','anchors',rows)
