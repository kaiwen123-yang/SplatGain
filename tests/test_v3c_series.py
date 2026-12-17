import tempfile
from pathlib import Path
import unittest

from experiments.v3b_report import read,save
from experiments.v3c_duel import slots
from experiments.v3c_series import PLAN,layout
from experiments.v3c_score import ORDER,validate


class Series(unittest.TestCase):
    def test_exposure(self):
        base=Path(__file__).resolve().parents[1]/'results/v3c/series'
        rows=read(base/'plan.csv')
        self.assertEqual({r['scene'] for r in rows},set(PLAN))
        for r in rows:
            data=tuple(int(r[k]) for k in ('pairs','poses','writes','references','scored','origin'))
            self.assertEqual(PLAN[r['scene']],data)
            self.assertEqual(int(r['scheduled'])-len(r['pose_gaps'].split()),data[2])
            self.assertEqual(int(r['queries'])-len(r['reference_gaps'].split()),data[4])
        main=[r for r in rows if 'recovery' not in r['scene']]
        self.assertEqual(sum(int(r['scored']) for r in main),287)
        self.assertEqual(sum(int(r['pairs']) for r in main),12333)

    def test_preserve_missing_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'track.csv'
            save(p,[dict(index=i,T_wc='' if i==8 else 'output') for i in range(17)])
            self.assertEqual(slots(p),[0,16])
        a,b=layout('1_desk2',Path('tum'),Path('track'))
        x,y=layout('1_desk2_recovery',Path('tum'),Path('track'))
        self.assertEqual(a,x)
        self.assertNotEqual(b,y)

    def test_fixed_step_exposure(self):
        for writes,seen in [(59,59),(72,72),(78,78),(99,83),(169,96),(452,96)]:
            rows=[dict(trial=i,method=method,inputs='a',track='b',cores=8,device='gpu',samples=150,
                       clients=1,mode='bench',steps=32,integrated=writes,seen=seen,binary='p',
                       gpu_mib=55.) for i,method in enumerate(ORDER)]
            validate(rows,writes)
            rows[0]['seen']-=1
            with self.assertRaises(ValueError):
                validate(rows,writes)
            rows[0]['seen']+=1
            rows[1]['integrated']-=1
            with self.assertRaises(ValueError):
                validate(rows,writes)
