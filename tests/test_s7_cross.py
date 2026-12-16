import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.s7_continuous import choose
from experiments.s7_refresh import rescue, pick


def read(name):
    with (Path(__file__).resolve().parents[1]/f"results/s7/{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class CrossingTests(unittest.TestCase):
    def test_sparse_and_saturated(self):
        free = np.array([True,False,True,True,True])
        np.testing.assert_array_equal(pick(free,4,11),[0,2,3,4])
        np.testing.assert_array_equal(pick(free,2,0),[2,4])
        np.testing.assert_array_equal(choose(free,None,5,2,"repair"),[2,4])

    def test_repair_nearest_and_ties(self):
        proposed = np.array([1,4,5])
        good = np.array([True,False,True,True,True,False])
        np.testing.assert_array_equal(rescue(proposed,good,3),[0,2,4])
        with self.assertRaises(ValueError):
            rescue(proposed,~good,3)
        with self.assertRaises(ValueError):
            rescue(np.array([1,1]),good,3)

    def test_legal_equal_count(self):
        rng = np.random.default_rng(41)
        for _ in range(30):
            a,b = rng.random((2,256))>.3
            ids = pick(a,100,0)
            chosen = choose(b,a,16,100,"repair")
            self.assertEqual(len(np.unique(chosen)),100)
            self.assertTrue(b[chosen].all())
            np.testing.assert_array_equal(np.intersect1d(ids,chosen),ids[b[ids]])

    def test_real_branches(self):
        r = read("cross")
        self.assertEqual(len(r),950)
        skip = {(x["room"],x["query"]):int(x["all_ok10"]) for x in r if x["operation"]=="skip"}
        self.assertEqual(len(skip),38)
        for x in r:
            self.assertEqual(int(x["all_ok10"])-skip[x["room"],x["query"]],int(x["repair"])-int(x["harm"]))
        acts = [x for x in r if x["operation"]=="both" and x["association"]==x["placement"]=="1"
                and x["priority"]=="0"]
        self.assertEqual(sum(int(x["selected"])==3072 for x in acts),4)
        v = read("continuous")
        self.assertEqual(len(v),380)
        arrivals = {(x["room"],x["query"]):int(x["all_ok10"]) for x in v
                    if x["arm"]=="standard" and x["clock"]=="arrival"}
        self.assertEqual(arrivals,{(x["room"],x["query"]):int(x["all_ok10"]) for x in acts})
        for x in v:
            if x["room"] in ("bonn","vista"):
                self.assertEqual((int(x["clip_changed"]),int(x["gain"]),int(x["harm"])),(0,0,0))

    def test_matching_camera_and_horizon(self):
        r = read("refresh")
        self.assertEqual(len(r),88)
        x = [p for p in r if p["room"]=="meeting" and p["query"]=="0004"]
        d = {(p["arm"],p["clock"]):int(p["gain"])-int(p["harm"]) for p in x}
        self.assertEqual(d["new_c1","arrival"]-d["new_c0","arrival"],-716)
        self.assertEqual(d["new_c1","final"]-d["new_c0","final"],56)
