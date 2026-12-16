"""Input-availability controls for partial motion-capture coverage."""
import csv
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3_map_transfer import valid_clock, locked_batches


class MatchedInputs(unittest.TestCase):
    def test_availability_uses_scheduled_indices(self):
        records = [dict(index=str(8*i), integrated=str(i % 2)) for i in range(4)]
        self.assertEqual(valid_clock(records, 30), {8, 24})
        for broken in (records[1:], list(reversed(records)), records[:-1]+[dict(index="24", integrated="2")]):
            with self.assertRaises(ValueError):
                valid_clock(broken, 30)

    def test_exact_solver_schedule(self):
        records = [dict(step=str(i+1), selected="24 16 0") for i in range(32)]
        self.assertEqual(locked_batches(records, [0, 8, 16, 24]), [[3, 2, 0]]*32)
        for spec in ("24 24 0", "0 8", "24 39 16"):
            records[-1]["selected"] = spec
            with self.assertRaises(ValueError):
                locked_batches(records, [0, 8, 16, 24])

    def test_matched_observations(self):
        root = ROOT/"results"/"v3"/"opt"/"fr2_desk"
        with (root/"availability.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        masks = {}
        for key in ("2_desk_supplied", "2_desk_matched", "2_desk_C0"):
            masks[key] = valid_clock([dict(index=r["index"], integrated=r[key]) for r in rows], 2893)
        self.assertEqual(len(masks["2_desk_C0"]), 362)
        self.assertEqual(len(masks["2_desk_supplied"]), 275)
        self.assertEqual(masks["2_desk_supplied"], masks["2_desk_matched"])
        with (root/"schedule.csv").open(encoding="utf-8") as stream:
            steps = list(csv.DictReader(stream))
        series = {k: locked_batches([dict(step=r["step"], selected=r[k]) for r in steps],
                                    sorted(mask)) for k, mask in masks.items()}
        self.assertEqual(series["2_desk_supplied"], series["2_desk_matched"])

    def test_missing_queries_are_counted(self):
        root = ROOT/"results"/"v3"/"opt"/"fr2_desk"
        with (root/"scores.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        groups = {}
        for r in rows:
            key = r["case"], r["renderer"], r["branch"]
            groups.setdefault(key, []).append((int(r["index"]), r["status"], r["all_rays"]))
            if r["status"] != "ok":
                self.assertEqual(r["all_rays"], "")
        expected = next(iter(groups.values()))
        self.assertEqual(len(expected), 72)
        self.assertEqual(sum(status == "ok" for _, status, _ in expected), 54)
        self.assertTrue(all(e == expected for e in groups.values()))


if __name__ == "__main__":
    unittest.main()
