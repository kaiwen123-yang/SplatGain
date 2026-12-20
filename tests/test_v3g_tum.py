import unittest
import numpy as np

from experiments.v3g_tum import transport


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([0, 1, 8, 9, 16, 17])
        self.ns = self.ids*12
        self.start = np.tile(np.eye(4), (6,1,1))
        self.start[:,0,3] = self.ids
        self.final = self.start.copy()
        self.final[2,1,3] = .8

    def test_anchor_gap_and_tail(self):
        for mode, expected in [('left', [0,0,.8,.8,0,0]), ('blend', [0,.1,.8,.7,0,0])]:
            result = transport(self.ids,self.ns,self.start,self.final,mode)
            np.testing.assert_allclose(result[:,1,3],expected)
            np.testing.assert_array_equal(result[::2], self.final[::2])
            gap = np.array([0,1,16,17,24,25])
            out = transport(gap,gap,self.start,self.final,mode)
            np.testing.assert_array_equal(out[1], self.start[1])

    def test_change_of_world_frame(self):
        Q = np.array([[0.,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]])
        self.final[2] = Q @ self.final[2]
        for mode in ('left','blend'):
            a = transport(self.ids,self.ns,self.start,self.final,mode)
            b = transport(self.ids,self.ns,Q@self.start,Q@self.final,mode)
            np.testing.assert_allclose(b,Q@a,atol=1e-12)

    def test_refuse_bad_stream(self):
        with self.assertRaises(ValueError):
            transport(self.ids,-self.ns,self.start,self.final,'blend')
        self.final[1,1,3] += .1
        with self.assertRaises(ValueError):
            transport(self.ids,self.ns,self.start,self.final,'left')
