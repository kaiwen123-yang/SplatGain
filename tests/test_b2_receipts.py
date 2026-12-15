from pathlib import Path
import csv
import json
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from experiments.b2_report import BASE, collect, SCENES
from splatgain.b2.network import forward
from splatgain.b2.features import graph


class ReceiptTests(unittest.TestCase):
    def test_all_timed_maps_match_quality(self):
        quality, costs = collect()
        self.assertEqual(len(costs), 80)
        self.assertEqual({r["scene"] for r in quality}, set(SCENES))
        self.assertEqual(len(quality), 310)
        for arm in ("cost_route", "cost_rule_stream", "route_shared", "rule_shared"):
            self.assertEqual(sum(r["audit"] == arm for r in costs), 12)

    def test_real_counterfactual_sets(self):
        data = json.loads((BASE/"finite_pairs.json").read_text(encoding="utf8"))
        for scene in ("vista", "bonn"):
            rows = data[scene]["records"]
            self.assertEqual(len(rows), 35 if scene == "vista" else 23)
            for row in rows:
                for case in row["subsets"]:
                    ids = set(case["drop"])
                    self.assertEqual(len(ids), 12)
                    effect = sum(delta for (i,j),delta in zip(row["edges"],row["second"],strict=True)
                                 if i in ids and j in ids)
                    self.assertEqual(case["quadratic"], case["unary"]+effect)

    def test_frozen_model_forward(self):
        g = np.random.default_rng(8)
        e,a,_ = graph(g.integers(0,100,(48,2)),g.random(48))
        f = g.random((1,48,13), dtype=np.float32)
        for src in ("bonn","vista"):
            for mode in ("plain","interaction","mlp"):
                d = json.loads((BASE/"models"/f"{src}_{mode}.json").read_text(encoding="utf8"))
                self.assertEqual((d["trained_on"], d["mode"]), (src, mode))
                w = {k:np.asarray(v,np.float32) for k,v in d["weights"].items()}
                m,p = forward(f,e[None],a[None],w,mode)
                self.assertTrue(np.isfinite(m).all() and np.isfinite(p).all())
                self.assertEqual(m.shape,(1,48))
                self.assertEqual(p.shape,(1,12 if mode=="interaction" else 0))

    def test_routing_never_uses_query_labels(self):
        for stem in ("route","holdout"):
            data = json.loads((BASE/(stem+".json")).read_text(encoding="utf8"))
            for rows in data.values():
                for variant in ("route_unary_fill", "route_interaction_fill"):
                    for event in rows[variant]["committed"]:
                        added = [p for p in event["kept"] if p>=48]
                        self.assertEqual(event["used_model"], len(added)==12)
                        if not event["used_model"] and event["pool"]==48:
                            self.assertEqual(event["kept"][:36], list(range(36)))
