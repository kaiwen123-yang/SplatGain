import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from s1_feedback import gates


class FeedbackTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"optional PyTorch")
    def test_causal_window(self):
        current = [[1,2],[1,1],[5,1]]
        self.assertEqual(gates(current),gates([[0,100]]+current))
        g = gates(current)
        self.assertTrue(g["latest"] and g["recent"])
        self.assertFalse(g["cautious"] or g["majority"])
        self.assertFalse(gates([[2,1]])["cautious"])

    def test_recount_decisions(self):
        data = json.loads((ROOT/"results/s1/feedback.json").read_text())
        for clip in data["clips"].values():
            self.assertEqual(len(clip["feedback"]),3*len(clip["events"])-1)
            for cm, row in clip["summary"].items():
                for k,r in row.items():
                    take = []
                    for i,e in enumerate(clip["events"]):
                        if torch is not None:
                            self.assertEqual(e["choice"], gates(clip["feedback"][:3*i+2]))
                        g,h = e["held_out"][cm]
                        if (g>h if k=="oracle" else e["choice"][k]):
                            take.append((g,h))
                    self.assertEqual(r["uses"],len(take))
                    self.assertEqual(r["net"],sum(g-h for g,h in take))
                    self.assertEqual(r["harm"],sum(h for g,h in take))
