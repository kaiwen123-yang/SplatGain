import unittest
import numpy as np
from experiments.v3h_stream_report import aggregate


class Accounting(unittest.TestCase):
    @staticmethod
    def row():
        return dict(index='39',readout='bounded',all_rays=10,edge_rays=3,channels=120,
                    scored='1',hit=8,all_miss=2,all_ok2=3,all_ok10=4,repairs2=0,harms2=0,
                    common=7,abs_m=.16,common_abs_m=.12,ref_common_abs_m=.12,edge_ok2=1,
                    all_near=3,far=1,sse=1.2)

    def test_missing_rays_and_common_gain(self):
        base=self.row()
        row=dict(base,all_ok2=4,repairs2=2,harms2=1,common_abs_m=.113)
        data=aggregate([row],[base])
        self.assertAlmostEqual(data['common_gain_mm'],1.)
        self.assertAlmostEqual(data['mae_cm'],2.)
        self.assertAlmostEqual(data['penalty_cm'],21.6)
        self.assertEqual(data['ok2_pct'],40.)
        self.assertEqual(data['miss_pct'],20.)
        self.assertAlmostEqual(data['psnr'],20.)

    def test_no_unpaired_or_disappearing_failure(self):
        base=self.row()
        for r in (dict(base,hit=9),dict(base,index=40),dict(base,all_ok2=4),
                  dict(base,scored='0'),dict(base,readout='raw')):
            with self.assertRaises(ValueError):
                aggregate([r],[base])


class UIDTests(unittest.TestCase):
    def test_sparse_ids_and_split(self):
        from experiments.v3h_transfer import remap
        ids=np.array([0,2,5,11])
        dst,retired,added=remap(ids,[0,2,3,3,0],15,20)
        np.testing.assert_array_equal(dst,[0,5,11,15,16])
        np.testing.assert_array_equal(retired,[2])
        self.assertEqual(added,2)

    def test_fail_on_invalid_record(self):
        from experiments.v3h_transfer import remap
        for g in ([2,0],[0,0,0],[1,4],[2,2,0]):
            with self.assertRaises(ValueError):
                remap(np.arange(3),g,3,8)
        with self.assertRaises(ValueError):
            remap(np.arange(3),[0,1,2,1],3,3)
