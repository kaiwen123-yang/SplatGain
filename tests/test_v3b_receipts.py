from pathlib import Path
import tempfile
import unittest

from experiments.v3b_report import metrics,save,transplant_tables
from experiments.v3b_report import read

BASE=Path(__file__).resolve().parents[1]/'results/v3b/system'


class Receipts(unittest.TestCase):
    def test_transplant_rejects_mismatched_manifest(self):
        path=BASE/'coupled'
        def part(name):
            return [r for r in read(path/(name+'.csv')) if r['scene']=='1_xyz' and r['arm']=='geo']
        tables={'runs':part('runs'),'queries':part('queries')}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            dest=root/'1_xyz/geo'
            dest.mkdir(parents=True)
            for k in ('summary','maps','views'):
                save(dest/(k+'.csv'),part('transplant_'+k))
            joined=transplant_tables(root,tables,['geo'])
            self.assertEqual(len(joined['transplant_views']),38)
            with self.assertRaises(ValueError):
                transplant_tables(root,tables,['seed'])
            tables['runs'][0]['sha']='incorrect'
            with self.assertRaises(ValueError):
                transplant_tables(root,tables,['geo'])
            tables['runs']=part('runs')
            tables['queries']=[r for r in tables['queries'] if r['index']!='39']
            with self.assertRaises(ValueError):
                transplant_tables(root,tables,['geo'])

    def test_feedback_counts_only_changed_edits(self):
        cfg=dict(attempts=2,scheduled=2,integrations=2,paced=0)
        frames=[dict(index=0,T_wc='p',tracking_ms=1,status='ok'),
                dict(index=8,T_wc='p',tracking_ms=1,status='ok',prior_edit=1,
                     prior_key=0,prior_epoch=0,map_rays=400)]
        edits=[dict(kind='edit',index=0,status='accepted',epoch=0,end=1.,expiry=2.,applied=0)]
        writes=[dict(index=i,integrated="1",epoch=0,history=i//8+1) for i in (0,8)]
        cfg['revisions']=0
        r=metrics(cfg,edits,writes,frames)
        self.assertEqual((r['feedback_after_commit'],r['feedback_after_edit']),(1,0))
        edits[0]['applied']=2
        self.assertEqual(metrics(cfg,edits,writes,frames)['feedback_after_edit'],1)
        frames[1]['prior_epoch']=1
        with self.assertRaises(ValueError):
            metrics(cfg,edits,writes,frames)

    def test_replay_and_support(self):
        for folder in ('coupled','clock','pipeline','repeated','active','graph','compact',
                       'compact_repeat','witness'):
            path=BASE/folder
            runs=read(path/'runs.csv')
            views=read(path/'queries.csv')
            for run in runs:
                self.assertLessEqual(int(run['peak_history']),16)
                self.assertLessEqual(int(run['feedback_after_edit']),int(run['modified']))
                rows=[r for r in views if r['scene']==run['scene'] and r['arm']==run['arm']]
                self.assertEqual(len(rows),4*{'1_desk':14,'1_xyz':19,'1_room':33,'1_desk2':15}[run['scene']])
                for r in rows:
                    if r['status']=='ok':
                        self.assertEqual(sum(int(r[k]) for k in ('ok10','near','far','miss')),int(r['valid']))
                if run['paced']=='1':
                    self.assertLessEqual(int(run['timely_updated']),int(run['timely']))
                    for r in rows:
                        if r['clock']=='available' and r['status']=='ok':
                            self.assertLess(int(r['key']),int(r['index']))
                            self.assertLessEqual(float(r['delivered_ms']),float(r['age_ms'])+1e-5)
        logs=read(BASE/'coupled/transplant_maps.csv')
        self.assertEqual(len(logs),12)
        self.assertTrue(all(r['original']==r['transplanted'] for r in logs if r['arm']=='seed'))

    def test_optimized_control_and_historical_gate(self):
        old={r['scene']:r['sha'] for r in read(BASE/'coupled/runs.csv') if r['arm']=='guard'}
        runs=read(BASE/'witness/runs.csv')
        self.assertEqual({r['scene']:r['sha'] for r in runs if r['arm']=='match'},old)
        self.assertEqual(len(old),4)
        writes=read(BASE/'witness/writes.csv')
        for r in writes:
            if r['arm']=='both':
                def count(key):
                    return int(r.get('delayed_'+key) or 0)
                self.assertEqual(count('witness_tested'),count('witness_blocked')+
                                 count('accepted')+count('over_budget'))
