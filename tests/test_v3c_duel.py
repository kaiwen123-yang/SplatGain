import unittest
import numpy as np

from experiments.v3c_lens import views
from experiments.v3c_score import paired,validate,summarize,ORDER,QUERY,AXES,PERF


def ledger():
    rows=[]
    for i,method in enumerate(ORDER):
        row=dict.fromkeys(AXES+PERF,1.)
        row.update(trial=i,method=method,track='frozen',inputs='same',device='local',
                   clients=1,cores=8,integrated=72,seen=72,steps=32,samples=800,mode='bench',
                   elapsed_s=i+1,psnr_db=10+i,binary='matching')
        rows.append(row)
    return rows


class MatchedRuns(unittest.TestCase):
    def test_reject_bad_trace(self):
        self.assertEqual(len(QUERY),14)
        self.assertEqual(set(QUERY)&set(range(0,573,8)),set())
        for key,value in [('integrated',71),('clients',2),('mode','check'),('cores',4),
                          ('track','new'),('inputs','different'),('device','other'),('binary','new')]:
            rows=ledger()
            rows[1][key]=value
            with self.assertRaises(ValueError):
                validate(rows)

    def test_aggregate(self):
        rows=ledger()
        a,b=summarize(rows)
        self.assertEqual(a['elapsed_s'],5.)
        self.assertEqual(b['elapsed_s'],4.)
        self.assertEqual(a['psnr_db'],13.5)
        self.assertEqual(b['psnr_db'],13.5)
        with self.assertRaises(ValueError):
            validate(rows[:-1])

    def test_paired_pixels(self):
        truth=np.array([0.,1.,2.,1.,1.,1.])
        a=np.array([1.,.5,2.,0.,1.,1.])
        b=np.array([1.,1.,0.,1.,1.,1.1])
        s=paired(a,b,truth)
        self.assertEqual((s['common'],s['sg_only'],s['go_only']),(3,2,2))
        self.assertAlmostEqual(s['sg_m'],.5)
        self.assertAlmostEqual(s['go_m'],.1)
