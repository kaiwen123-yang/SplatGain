import unittest
from experiments.v3j_protocol import keep,queries,lap,LAPS


class Splits(unittest.TestCase):
    def test_source_ownership(self):
        for n in LAPS:
            ids=keep(n)
            self.assertEqual(len(ids),[2280,2358,2310][n-1])
            self.assertEqual(set(map(lap,ids)),set(LAPS)-{n})
            self.assertFalse(set(ids).intersection(queries(n)))
            for i in ids[1::3]:
                self.assertIn(i-3,ids)
                self.assertIn(i+3,ids)
            self.assertEqual(len(queries(n)),[398,372,388][n-1])
        pool=[k for n in LAPS for k in queries(n)]
        self.assertEqual(pool,list(range(308,9568,8)))
        self.assertEqual([lap(k) for k in (303,304,3487,3488,6463,6464,9567,9568)],[0,1,1,2,2,3,3,0])
        with self.assertRaises(ValueError):
            keep(0)
