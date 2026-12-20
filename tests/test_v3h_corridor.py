import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.v3h_common import select
from experiments.v3h_inputs import writes


class SharedInput(unittest.TestCase):
    def setUp(self):
        self.manifest=[dict(id=i,t=i*33333333,map=int(i%8 in (0,3,6)))
                       for i in range(10204) if i%8!=4]

    def test_full_schedule(self):
        ids=writes(self.manifest)
        self.assertEqual(len(ids),3827)
        self.assertFalse(set(ids)&set(range(4,10204,8)))
        self.manifest[0]['map']=0
        with self.assertRaises(ValueError):
            writes(self.manifest)

    def test_exclude_queries_reordering_and_missing_writes(self):
        active=[r['id'] for r in self.manifest if not r['map']]
        ids=np.asarray([r['id'] for r in self.manifest if r['id'] not in active[:6]])
        poses=np.tile(np.eye(4),(len(ids),1,1))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'poses.npz'
            np.savez(path,ids=ids,poses=poses)
            self.assertEqual(len(select(self.manifest,path)),3827)
            for variant in (ids[::-1],np.r_[ids[:-1],10204]):
                np.savez(path,ids=variant,poses=poses)
                with self.assertRaises(ValueError):
                    select(self.manifest,path)
