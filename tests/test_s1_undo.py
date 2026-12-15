import json
from pathlib import Path
import unittest


class Reversals(unittest.TestCase):
    def test_all_substitutions_and_endpoints(self):
        root = Path(__file__).resolve().parents[1]/"results"/"s1"
        def read(key):
            return json.loads((root/(key+".json")).read_text(encoding="utf8"))
        clips = read("horizon")["clips"]
        runs = read("undo")["cases"]
        self.assertEqual(len(runs),3)
        for r in runs:
            prior = next(x for x in clips[r["scene"]] if x["query"]==r["uid"])
            h = r["long"]-r["short"]
            full = (1<<h)-1
            data = r["rows"]
            self.assertEqual(len(data),2+2*h)
            self.assertEqual(len(r["effects"]),h)
            self.assertEqual(data["0"],prior[str(r["short"])])
            self.assertEqual(data[str(full)],prior[str(r["long"])])
            def value(mask):
                return sum(row[1] for row in data[str(mask)]["scores"]["full_10"])
            for i,uid in enumerate(sorted(r["effects"])):
                self.assertEqual(r["effects"][uid],[value(1<<i)-value(0),
                                  value(full^(1<<i))-value(full)])
