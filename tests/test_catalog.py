import csv
from pathlib import Path
import unittest
from urllib.parse import urlparse


class CatalogTests(unittest.TestCase):
    def test_sources(self):
        directory = Path(__file__).resolve().parents[1] / "docs" / "datasets"
        names = set()
        for f in sorted(directory.glob("*.csv")):
            with f.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ("name modality time_pose geometry "
                    "split_or_revisit access license use limits source download").split())
                for row in reader:
                    self.assertNotIn(None, row)
                    self.assertTrue(all(v and v.strip() for v in row.values()))
                    name = row["name"].strip().casefold()
                    self.assertNotIn(name, names)
                    names.add(name)
                    for key in ("source", "download"):
                        url = urlparse(row[key])
                        self.assertIn(url.scheme, ("https", "http"))
                        self.assertTrue(url.hostname and not url.username and not url.password)
        self.assertGreaterEqual(len(names), 89)
        self.assertTrue({"mushroom", "tum rgb-d", "icl-nuim", "vista3d"} <= names)
