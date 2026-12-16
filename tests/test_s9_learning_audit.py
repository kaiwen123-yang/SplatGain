"""CPU checks with public S8 tables only."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import s9_learning_audit as audit

SOURCE = Path(__file__).resolve().parents[1]/"results/s8"


class LearningAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tables = audit.audit(SOURCE)
        cls.windows = tables["learning.csv"]
        cls.votes = tables["learning_labels.csv"]
        cls.pooled = {(r["mode"], r["seed"]): r for r in tables["learning_summary.csv"]
                      if r["room"] == "pooled"}

    def test_unique_natural_support(self):
        self.assertEqual(len(set(r["frozen"] for r in self.windows)), 30)
        self.assertEqual(sum(int(r["rays"]) for r in self.windows), 9018379)
        self.assertTrue(all(float(r["analytic_fit_gain"]) > 0 for r in self.windows))
        self.assertEqual(sum(int(r["reassoc_d10"]) for r in self.windows), 1464)
        self.assertEqual(sum(r["analytic_d10"] for r in self.windows), 2069)
        self.assertEqual(self.pooled["analytic", 0]["win_standard"], 21)

    def test_oracle_per_window_not_across_seeds(self):
        self.assertEqual(sum(r["oracle2_d10"] for r in self.windows), 5269)
        self.assertEqual(sum(r["oracle3_d10"] for r in self.windows), 5432)
        for key, expected in (("d_all_ok10", [391, -162, -680]),
                              ("oracle2_extra", [223, 194, 189]),
                              ("oracle3_extra", [149, 100, 101])):
            self.assertEqual([self.pooled["signed", s][key] for s in audit.SEEDS], expected)
        self.assertEqual(sum(self.pooled["signed", s]["win_analytic"] for s in audit.SEEDS), 29)

    def test_labels_missing_and_ties_distinct(self):
        self.assertEqual(Counter(r["direction"] for r in self.windows),
                         {"agree": 15, "oppose": 11, "tie": 1, "": 3})
        self.assertEqual([self.votes[0][f"mass{i}"] for i in range(4)], [12, 3, 8, 4])
        self.assertEqual(sum(v["mass3"] for v in self.votes if v["artificial_deletion"]), 95)

    def test_reject_support_drift(self):
        read = audit.read

        def corrupt(path):
            for row in read(path):
                if path.name == "full_refresh.csv" and row["mode"] == "signed":
                    row["all_rays"] = "0"
                yield row
        with patch.object(audit, "read", corrupt), self.assertRaisesRegex(ValueError, "support"):
            audit.audit(SOURCE)

    def test_do_not_replace_existing_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"learning_labels.csv").write_text("occupied", encoding="utf8")
            with self.assertRaises(FileExistsError):
                audit.save(SOURCE, path)
            self.assertFalse((path/"learning.csv").exists())


if __name__ == "__main__":
    unittest.main()
