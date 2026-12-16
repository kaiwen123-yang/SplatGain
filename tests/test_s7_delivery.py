import csv
import unittest

import numpy as np

from experiments.s7_delivery import ROOT, ROOMS, audit, fifo, provisional, receipts, split, summary, uniform


class Publication(unittest.TestCase):
    def test_no_lookahead_and_closed_deadline(self):
        # The fourth input has zero service but cannot be used at the first query.
        idx, dt = uniform([100, 100, 100, 0, 90, 101], 100)
        self.assertEqual(idx, [2, 4])
        self.assertEqual(dt, [0, -1])
        self.assertEqual(uniform([301, 1, 1], 100)[0], [-1])
        self.assertEqual(uniform([650, 1, 1, 1, 1, 1], 100)[0], [-1, -1])

    def test_nonuniform_releases(self):
        costs = [5, 5, 105, 5, 5, 105]
        idx, dt = fifo(costs, [0, 100, 200, 400, 500, 600], [300, 710])
        self.assertEqual(idx, [1, 5])
        self.assertEqual(dt, [-5, 5])
        for bad in ([0, 0, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                fifo([1, 2, 3], bad, [3])
        for bad in ([0, -1, 0], [0, np.inf, 0], []):
            with self.assertRaises(ValueError):
                uniform(bad, 100)

    def test_conservative_publication(self):
        trial = dict(elapsed=[50, 50, 120] * 3, edits=[dict(decision_ms=25)] * 3)
        idx, dt = [1, 4, 8], [-20, -21, 0]
        self.assertEqual(provisional(trial, idx, dt, 5).tolist(), [True, False, False])
        self.assertEqual(provisional(trial, [0, 4, 8], dt, 0).tolist(), [False, True, False])
        trial["edits"][0]["decision_ms"] = 121
        with self.assertRaises(ValueError):
            provisional(trial, idx, dt, 0)

    def test_lag_identity_with_signed_gains(self):
        self.assertEqual(split(100, 93, 77, 78, 93), (7, -15, -8))
        self.assertEqual(split(93, 100, 92, 91, 87), (-7, 4, 8))

    def test_summary_pairs_and_repeat(self):
        computed = list(summary(ROOT / "results/s7/delivery.csv"))
        with (ROOT / "results/s7/delivery_summary.csv").open(encoding="utf8", newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [{k: str(v) for k, v in r.items()} for r in computed])
        self.assertEqual(len(computed), 104)
        for r in computed:
            strong = r["window"] == "budget11"
            self.assertEqual(r["queries"], 76 if strong else 228)
            self.assertEqual(r["valid"], 22839198 if strong else 68517594)
            self.assertEqual(sum(r["keep_"+k] for k in ("wins", "ties", "losses")), 5 if strong else 15)
            if r["arm"] == "fixed_middle2" and r["clock"] == "100":
                self.assertEqual(r["local_wins"], 2 if r["window"] == "follow" else 1)

    def test_archived_views_and_recomputed_clocks(self):
        docs = {(room, source): doc for room in ROOMS for source, doc in receipts(room).items()}
        self.assertEqual(len(docs), 31)
        self.assertEqual(sum(audit(doc) for doc in docs.values()), 6656)
        with (ROOT / "results/s7/delivery.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        # Follow-up including the repeated corridor: 16 rooms/seeds, five arms, two
        # orders, nine timings. Strong and keep: five rooms, two orders, seven timings.
        self.assertEqual(len(rows), 16*5*2*9 + 5*2*2*7)
        seen = set()
        for row in rows:
            room, source, clock = row["room"], row["source"], row["clock"]
            rep = int(row["order"]) - 1
            key = row["arm"]
            if key not in ("keep", "strong"):
                key += "_" + row["seed"]
            seen.add((room, source, clock, key, rep))
            doc = docs[room, source]
            arm = doc["arms"][key]
            base = doc["arms"]["keep"]
            self.assertEqual(int(row["queries"]), len(arm["arrival"]["per_view"]))
            self.assertLessEqual(int(row["provisional"]) + int(row["stale"]), int(row["queries"]))
            if "_publish" not in clock:
                self.assertEqual(int(row["provisional"]), 0)
            for col, tol in enumerate(("10", "5")):
                counts = arm["arrival"]["counts"][tol]
                self.assertEqual(int(row["valid"]), sum(counts))
                self.assertEqual(int(row["full_gain"+tol]), counts[1] - base["arrival"]["counts"][tol][1])
                self.assertEqual(int(row["score"+tol]) - int(row["keep"+tol]),
                                 sum(int(row[k+tol]) for k in ("full_gain", "base_lag", "edit_lag")))
                if clock in ("100", "150"):
                    original = doc["deadlines"][key][rep][clock]
                    self.assertEqual(int(row["score"+tol]), original["correct"][col])
                    lag = [3*j+2-r for j, r in enumerate(original["latest"])]
                    self.assertEqual(int(row["lag_sum"]), sum(lag))
                    self.assertEqual(int(row["lag_max"]), max(lag))
        self.assertEqual(len(rows), len(seen))
