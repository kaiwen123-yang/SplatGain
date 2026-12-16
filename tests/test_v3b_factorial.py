import unittest
from pathlib import Path
from experiments.v3b_factorial import (ADDITIONAL,CONTRAST,MATCHES,METRICS,
                                        aggregate,check_config,per_run)
from experiments.v3b_report import read
from experiments.v3b_scorecard import collect, render


class Factorial(unittest.TestCase):
    def test_scorecard_is_reproducible(self):
        path=Path(__file__).resolve().parents[1]/'results/v3b'
        data=collect(path/'system')
        self.assertEqual(len(data),20)
        self.assertTrue(all(len(methods)==4 for methods in data.values()))
        self.assertEqual(render(path/'system'),(path/'compare.html').read_text(encoding='utf8'))

    def test_measured_pairs_and_baseline_identity(self):
        path=Path(__file__).resolve().parents[1]/'results/v3b/system'
        root=path/'factorial'
        expected=read(root/'means.csv')
        self.assertEqual(len(expected),60)
        for clock in ['final','prefix']:
            for projection in ['bounded','original']:
                data=list(per_run(root,path/'coupled',clock,projection))
                self.assertEqual(sum(r['baseline_equal']==1 for r in data),4)
                self.assertEqual(sum(int(r['attempts']) for r in data),29304)
                for row in aggregate(data,clock,projection):
                    oracle,=[r for r in expected if all(r[k]==row[k] for k in
                             ['clock','projection','scene','method'])]
                    for key,value in row.items():
                        if isinstance(value,(int,float)):
                            self.assertAlmostEqual(value,float(oracle[key]),places=8)

    def test_macro_uses_seed_and_scene(self):
        rows=[]
        for scene,method,seed in MATCHES:
            delta={'geo':0,'mlp':1,'plain':-1}[method]
            row={k:0. for k in METRICS+ADDITIONAL+CONTRAST}
            row.update(scene=scene,method=method,seed=seed,ok2_pct=5-delta,
                       hit_l1_cm={11:1.,29:2.,47:3.}[seed]+delta+4*(scene=='1_room'))
            rows.append(row)
        summary=list(aggregate(rows,'final','bounded'))
        main,=[r for r in summary if r['scene']=='macro' and r['method']=='geo']
        self.assertAlmostEqual(main['hit_l1_cm'],3)
        self.assertAlmostEqual(main['seed_sd_cm'],1.)
        self.assertEqual(main['wins_vs_mlp_hit_l1_cm'],12)
        self.assertEqual(main['wins_vs_plain_hit_l1_cm'],0)
        self.assertEqual(main['wins_vs_plain_l1_miss1m_cm'],0)
        with self.assertRaises(ValueError):
            list(aggregate(rows[1:],'final','bounded'))
        with self.assertRaises(ValueError):
            list(aggregate(rows+[rows[0]],'final','bounded'))

    def test_config_drift(self):
        cfg=dict(model='geo_11',front='full',anchors='fixed',feedback='1',sync='1',
                 paced='0',guard='0',guard_delay='0',delay='1',window='16',
                 graph='1',compact='1',stride='1',active_keys='0')
        check_config(cfg,'geo_11')
        for key,change in [('model','mlp_11'),('stride','2'),('front','fast'),('guard','1')]:
            with self.assertRaises(ValueError):
                check_config(dict(cfg,**{key:change}),'geo_11')
