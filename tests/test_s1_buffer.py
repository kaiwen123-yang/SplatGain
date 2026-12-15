"""Check delayed birth confirmation, removal and all saved denominators."""
import unittest
import numpy as np

from experiments.s1_buffer import (FORCE, MODES, SIMPLE, ROOT, Map, Pending, State,
                                  empty, ids, load, resolve, supported)
from splatgain.real.sequence import Frame


class BufferTests(unittest.TestCase):
    def test_reprojection_and_removal_by_identity(self):
        q = Frame("7", .5, np.eye(3), np.eye(4), np.zeros((1,3,3)), np.array([[1.,0.,1.2]]))
        p = np.zeros((5,8), np.float32)
        p[:, 0] = np.arange(5)
        p[:, 2] = [1., 1., 1., 1., -1.]
        p[:, 7] = .78
        keys = ids(6, np.arange(5), [])
        pending = Pending(keys, p)
        np.testing.assert_array_equal(supported(p, q), [True,False,False,False,False])
        wait, yes, no = resolve(empty(), pending, q, "wait")
        self.assertEqual((yes, no), (1,4))
        np.testing.assert_equal(wait.keys, keys[:1])
        x = p[::-1].copy()
        x[:, 7] = .25
        old = Map(State(x, np.ones((5,4))), keys[::-1])
        soft, yes, no = resolve(old, pending, q, "soft")
        self.assertEqual((yes,no), (1,4))
        np.testing.assert_array_equal(soft.keys, wait.keys)
        np.testing.assert_array_equal(soft.state.points, wait.state.points)
        np.testing.assert_array_equal(soft.state.velocity[0], [1.,1.,1.,0.])
        self.assertTrue(np.all(old.state.points[:,7] == .25))

    def test_archive_ledger(self):
        archive = load(ROOT/"results/s1/buffer.json")
        self.assertEqual(len(archive["clips"]), 4)
        for case in archive["clips"].values():
            for policy in (SIMPLE, FORCE):
                d = case[policy]
                first = d["logs"]["original"][0]
                for mode in MODES:
                    rows = d["logs"][mode]
                    self.assertEqual(rows[0], first)
                    if mode != "original":
                        for a,b in zip(rows, rows[1:]):
                            self.assertEqual(a["band"], b["accepted"]+b["rejected"])
                for when in ("prefix", "final"):
                    for reg, variants in d[when]["tables"].items():
                        original = np.array(variants["original"])
                        for mode in MODES:
                            table = np.array(variants[mode])
                            np.testing.assert_array_equal(table.sum(1), original.sum(1))
                            self.assertEqual(int(table[:,1].sum()-table[1].sum()),
                                             sum(v[reg][mode] for v in d[when]["per_query"]))

    def test_targeted_forks(self):
        recorded = load(ROOT/"results/s1/attribution_path.json")["cases"]
        buffers = load(ROOT/"results/s1/buffer.json")["clips"]
        for source in recorded:
            row = next(c for c in buffers[source["scene"]]["cases"]
                       if all(c[k] == source[k] for k in ("write","query","context","exchange_prior_velocity")))
            self.assertEqual(row["original"]["effects"]["original"], source["rows"][-1]["cumulative"])
