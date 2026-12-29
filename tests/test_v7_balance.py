import unittest
from experiments.v7_balance import balance,compare,pairs,encode,ratios,SCALARS,RATES
from experiments.v7_protocol import SEEDS,arms


class SiteBalance(unittest.TestCase):
    def test_weight(self):
        table={"one_a":{"x":100.},"one_b":{"x":0.},"two_a":{"x":20.},"three_a":{"x":None}}
        self.assertEqual(balance(table,"x"),35.)
        self.assertEqual(balance(table,"x","one"),20.)
        self.assertEqual(balance(table,"x","three"),35.)
        self.assertIsNone(balance({"three_a":table["three_a"]},"x"))
        self.assertEqual(encode([{"x":None}]),b"x\nNA\n")

    def test_paired(self):
        x={s:{"missing":v}for s,v in zip(("a_x","a_y","b_z","c_x"),(10.,40.,30.,None))}
        y={s:{"missing":v}for s,v in zip(x,(15.,49.,27.,None))}
        t=compare(x,y,"missing")
        self.assertEqual((t["delta"],t["minimum"],t["maximum"]),(-2.,-7.,3.))
        self.assertEqual((t["objects"],t["objects_better"],t["objects_worse"]),(3,2,1))
        self.assertEqual((t["places"],t["places_better"],t["places_worse"]),(2,1,1))
        y["c_x"]["missing"]=0.
        with self.assertRaises(ValueError):
            compare(x,y,"missing")

    def test_support(self):
        r={k:0 for k in SCALARS}
        r.update({k:0 for values in RATES.values()for k in values})
        r.update(obj7_n=10,obj7_hit=1)
        v=ratios(r)
        self.assertIsNone(v["narrow3"])
        self.assertEqual(v["narrow7"],10.)
        r["obj3_hit"]=1
        with self.assertRaises(ValueError):
            ratios(r)

    def test_grid(self):
        controls=[(l,r)for j in SEEDS for l,r in pairs(j)]
        self.assertEqual(len(controls),len(set(controls)))
        self.assertTrue(all(l in arms()and r in arms()and l!=r for l,r in controls))


if __name__=="__main__":
    unittest.main()
