import json
from pathlib import Path
import unittest
import numpy as np

from experiments.v3b_report import read
from experiments.v3c_table import evidence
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
    def test_published_ledger(self):
        base=Path(__file__).resolve().parents[1]/'results/v3c/desk'
        s,g=evidence(base)
        self.assertEqual((s['runs'],g['runs']),(4,4))
        receipt=json.loads((base/'receipt.json').read_text())
        self.assertEqual(receipt['original/00_original']['integrated'],71)
        self.assertLess(max(receipt['native_color']['parity']),1.)
        runs=read(base/'runs.csv')
        renders=read(base/'render.csv')
        memory=read(base/'memory.csv')
        views=read(base/'views.csv')
        alternate=read(base/'mean_depth.csv')
        for r in runs:
            index=r['trial']
            def subset(rows):
                return [q for q in rows if q['trial']==index]
            if r['method']=='go':
                rec=receipt[f'measured/{int(index):02}_go']
                self.assertEqual(rec['integrated_ids'],list(range(0,573,8)))
                self.assertEqual(rec['dropped_ids'],[])
                self.assertEqual(rec['ply'],r['map_sha'])
                self.assertEqual(rec['binary'],r['binary'])
            self.assertEqual([int(q['index']) for q in subset(renders)],list(range(573)))
            self.assertAlmostEqual(float(r['rgb_ms']),np.median([float(q['host_rgb_ms']) for q in subset(renders)]))
            self.assertEqual(max(int(q['gpu_clients']) for q in subset(memory)),1)
            self.assertAlmostEqual(float(r['gpu_mib']),max(int(q['device_bytes']) for q in subset(memory))/2**20-float(r['idle_mib']))
            q,=subset(alternate)
            self.assertEqual(q['hits'],r['hits'])
            for mode in ['raw','bounded']:
                part=[v for v in subset(views) if v['mode']==mode]
                self.assertEqual([int(q['index']) for q in part],QUERY)
                self.assertEqual(sum(int(q['valid']) for q in part),3208480)
                if mode=='bounded':
                    l1=sum(float(q['l1_sum_m']) for q in part)*100/sum(int(q['hit']) for q in part)
                    self.assertAlmostEqual(l1,float(r['hit_l1_cm']))
        self.assertEqual(len(read(base/'paired.csv')),56)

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
