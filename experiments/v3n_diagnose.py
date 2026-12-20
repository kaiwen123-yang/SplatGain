"""Post-evaluation mechanism audit. Never use these measurements to choose a model."""
from pathlib import Path
import os
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3l_external import SCENES
from experiments.v3n_stream import GRID,EXTRA,REVISIT


def diagnose():
    root=Path(os.environ['DATA'])
    result=[]
    for scene in SCENES:
        for arm,seed in GRID+EXTRA+REVISIT:
            events=read(root/f'maps/{scene}/{arm}_{seed}/events.csv')
            rows=[r for r in events if int(r['tail'])==0]
            def total(key):return sum(int(r.get(key,0)) for r in rows)
            def array(key):return np.array([float(r[key]) for r in rows])
            assert len(rows)==len(events)-1
            attempts=total('writes')//2
            withdrawn=total('rollback')//2
            assert total('positive_dropped')+total('harmful_dropped')<=withdrawn
            poselogs='shift_mm' in rows[0]
            result.append(dict(scene=scene,arm=arm,seed=seed,windows=len(rows),attempts=attempts,
                withdrawn=withdrawn,helpful_dropped=total('positive_dropped'),harmful_dropped=total('harmful_dropped'),
                harmful_kept=total('harmful_kept'),unsupported=total('unsupported'),distinct_births=total('births_apart'),
                pose_cap=int((array('shift_mm')>=19.9999).sum()) if poselogs else '',
                rotation_cap=int((array('turn_deg')>=.99999).sum()) if poselogs else '',
                sum_shift_mm=float(array('shift_mm').sum()) if poselogs else '',
                changed=total('review_changed'),profile_change=total('reranked')))
    publish(Path('results/v3n'),'diagnosis',result)
    for name in ['joint','analytic','mlp','free','coupled','poseonly','fusion','fusionbase']:
        for tag,flag in [('dev',True),('training',False)]:
            chosen=[x for x in result if x['arm']==name and x['scene'].startswith('1_')==flag]
            stats=[sum(r[k] or 0 for r in chosen) for k in ['windows','withdrawn','helpful_dropped','harmful_dropped',
                                                              'harmful_kept','pose_cap','rotation_cap','changed','profile_change']]
            print(name,tag,*stats,flush=True)


if __name__=='__main__':diagnose()
