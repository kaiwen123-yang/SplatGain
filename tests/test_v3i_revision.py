from pathlib import Path
import csv
import unittest
import numpy as np

from experiments.v3i_compact import choose
from experiments.v3i_gap import eligibility,lap_masks,refold_block
from splatgain.v3i_fusion import Ledger


ROOT=Path(__file__).resolve().parents[1]/'results'/'v3i'


def rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


class RevisionEvidence(unittest.TestCase):
    def test_restore_all_recorded_source_actions(self):
        log=rows('undo.csv')
        self.assertEqual(len(log),2)
        for tag,src in [('fixed','edits.csv'),('refined','revised_edits.csv')]:
            item,=[r for r in log if r['track']==tag]
            evidence,=[r for r in rows(src) if r['version']=='evidence']
            self.assertEqual(item['withdrawals'],evidence['revoked'])
            self.assertEqual(int(item['restore_mismatch']),0)
            self.assertEqual(int(item['points']),12069191)

    def test_exact_trajectory_and_corruption_denominators(self):
        records=rows('graph.csv')
        self.assertEqual(len(records),5)
        for r in records:
            self.assertEqual((r['common'],r['pairs'],r['pairs_1s']),('8923','411','7619'))
        self.assertEqual(records[0]['edges'],'15')
        self.assertEqual(records[1]['edges'],'201')
        a,b=rows('ledger.csv')[0],rows('revised_ledger.csv')[0]
        self.assertEqual(a['trajectory'],b['prior'])
        for k in ('writes','input_sha','groups','points'):
            self.assertEqual(a[k],b[k])

    def test_subsampling_is_deterministic_and_in_bounds(self):
        points=np.random.default_rng(3).normal(size=(243,3))
        points[:,2]=3.
        K=np.array([[400,0,320],[0,400,240],[0,0,1.]])
        ids=choose(points,np.eye(4),K)
        self.assertEqual(len(ids),30)
        self.assertTrue((np.diff(ids)>0).all())
        np.testing.assert_array_equal(ids,choose(points,np.eye(4),K))
        with self.assertRaises(ValueError):
            choose(points,np.eye(4),K,0)

    def test_exclude_every_support_and_review_frame(self):
        keys=np.array([3,43,83,123,163])
        d=np.array([[3,0],[43,10],[83,43],[123,37],[163,155]])
        np.testing.assert_array_equal(eligibility(keys,d,36,8),[True,False,False,False,True])
        np.testing.assert_array_equal(eligibility(keys,d,36,32),[True,False,False,False,True])
        np.testing.assert_array_equal(eligibility(keys,d,36,33),[False,False,False,False,True])

    def test_heldout_is_not_a_distant_view_guarantee(self):
        records=rows('retrieval.csv')
        self.assertEqual(len(records),4)
        for r in records:
            self.assertEqual((r['views'],r['valid']),('1275','192565612'))
            if r['exclude']=='32':
                self.assertEqual(int(r['adjacent']),0)
            else:
                self.assertGreater(int(r['adjacent']),1200)

    def test_lap_exclusion_checks_all_sources_boundary_and_group_count(self):
        keys=np.array([3,43,83,123,163])
        d=np.array([[3,40],[43,0],[83,80],[123,-50000],[163,79]])
        masks=lap_masks(keys,d,40,80)
        np.testing.assert_array_equal(masks['exclude_lap'],[False,False,True,True,False])
        self.assertEqual(int(masks['random_groups'].sum()),2)
        np.testing.assert_array_equal(masks['random_groups'],lap_masks(keys,d,40,80)['random_groups'])
        for name in ('lap_fixed.csv','lap_revised.csv'):
            table=rows(name)
            self.assertEqual(len(table),9)
            self.assertEqual(sum(int(r['views']) for r in table[::3]),289)
            for i in range(0,9,3):
                batch=table[i:i+3]
                self.assertEqual([r['mode'] for r in batch],['all','exclude_lap','random_groups'])
                self.assertEqual(batch[1]['groups'],batch[2]['groups'])
                self.assertEqual(len({(r['views'],r['valid'],r['section']) for r in batch}),1)
                self.assertEqual(int(batch[0]['groups']),1276)

    def test_refold_keeps_non_target_contributions_and_rejects_target_anchor(self):
        data=np.arange(48,dtype='f').reshape(4,2,6)
        w=np.array([[1,1],[.5,0],[1,1],[.5,1]],dtype='f')
        ledger=Ledger(np.array([3,43,51,83]),np.zeros((4,2),dtype='i4'),data,w)
        before=ledger.check()
        actual,n=refold_block(ledger,43,83)
        self.assertEqual(n,3)
        expected=(data[0]+w[3,:,None]*data[3])/(1+w[3,:,None])
        np.testing.assert_allclose(actual,expected)
        for x,y in zip(ledger.check(),before,strict=True):
            np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):
            refold_block(ledger,3,51)

    def test_gap_and_compact_denominators(self):
        gap=rows('gap.csv')
        limited=rows('compact.csv')
        self.assertEqual((len(gap),len(limited)),(6,4))
        for tag in ('fixed','revised'):
            g=[r for r in gap if r['track']==tag]
            self.assertEqual([r['mode'] for r in g],['0','8','32'])
            self.assertTrue(all(r['views']=='319' and r['valid']=='47518353' for r in g))
            a,b=[r for r in limited if r['track']==tag]
            self.assertTrue(int(b['combined'])<=2020025)
            self.assertEqual(int(b['combined']),int(a['gaussians'])+int(b['proxy']))
            self.assertGreater(int(b['proxy']),0)
            for f in ('valid','hits','mae_cm','ok10_pct','edge10_pct'):
                self.assertEqual(a[f],b[f])
