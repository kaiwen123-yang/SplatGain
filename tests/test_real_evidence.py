from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.verify import load, audit


class PublicEvidenceTests(unittest.TestCase):
    def test_public_counts_hashes_and_branches(self):
        folder = ROOT / "results/real_v1"
        checks = load(folder / "checks.json")
        for key, events, queries, probes in (("bonn", 24, 8, 1104), ("vista", 36, 12, 1680)):
            for label in ("probes", "report"):
                path = folder / f"{key}_{label}.json.gz"
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 checks[key][label + "_sha256"])
            summary = load(folder / f"{key}_report.json.gz")
            self.assertEqual(audit(summary), dict(events=events, queries=queries,
                                                   checked_tables=(8*events-2)*10))
            profiles = load(folder / f"{key}_probes.json.gz")
            self.assertEqual(sum(len(x["points"]) for x in profiles), probes)
            for row, probe in zip(summary["events"], profiles, strict=True):
                self.assertEqual(row["after"], probe["after"])
                full = row["scores"]["paired"]["10cm"]["regions"]["full"]
                self.assertEqual(full["transitions"], probe["joint"]["transitions"])
                self.assertEqual(probe["sum_marginals"]["net"], sum(p["net"] for p in probe["points"]))

    def test_reject_corrupt_transition_and_incomplete_sequence(self):
        report = load(ROOT / "results/real_v1/bonn_report.json.gz")
        broken = deepcopy(report)
        broken["events"][0]["scores"]["insert"]["10cm"]["regions"]["full"]["transitions"][0][0] += 1
        with self.assertRaises(ValueError):
            audit(broken)
        report["events"].pop()
        with self.assertRaises(ValueError):
            audit(report)
