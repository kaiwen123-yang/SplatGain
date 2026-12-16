"""Endpoint identity, matched future associations and intervention costs."""
import csv
from pathlib import Path
import unittest


def read(arm, name):
    path = Path(__file__).resolve().parents[1]/"results"/"v3b"/"map"/arm/name
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Effects(unittest.TestCase):
    def test_identical_measurement_support(self):
        old = {(r["case"], r["index"], r["renderer"], r["clock"]): r
               for r in read("live", "scores.csv") if r["arm"] == "base"}
        rows = read("effects", "scores.csv")
        self.assertEqual(len(rows), 446)
        for row in rows:
            ref = old[row["case"], row["index"], row["renderer"], row["clock"]]
            for k in ("edge", "valid", "channels", "status"):
                self.assertEqual(row[k], ref[k])
            if row["arm"] in ("locked", "base"):
                self.assertEqual(row["points"], ref["points"])
            if row["arm"] == "base":
                self.assertEqual(row, ref)

    def test_output_rows_after_intervention(self):
        events = read("effects", "events.csv")
        self.assertEqual(len(events), 531)
        for case in ("xyz_C7", "desk2_R5"):
            rows = [r for r in events if r["case"] == case]
            def signatures(arm):
                return [(r["index"], r["matched"], r["added"], r["points"])
                        for r in rows if r["arm"] == arm]
            base = signatures("base")
            self.assertEqual(signatures("locked"), base)
            modified = signatures("centre")
            self.assertEqual(modified[:5], base[:5])
            self.assertNotEqual(modified[5], base[5])


if __name__ == "__main__":
    unittest.main()
