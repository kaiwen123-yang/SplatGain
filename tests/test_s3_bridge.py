import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]/"results/s3"


class Bridge(unittest.TestCase):
    def test_feedback_and_trajectories(self):
        clips = json.loads((ROOT/"bridge.json").read_bytes())["clips"]
        for name,d in clips.items():
            original = json.loads((ROOT/f"live/{name}.json").read_bytes())
            self.assertEqual(original["manifest"],d["manifest"])
            self.assertNotEqual(d["paths"]["tracked"]["trajectory"],d["paths"]["given"]["trajectory"])
            for family,record in d["paths"].items():
                r = record["arms"]
                self.assertEqual(len(r),13)
                for label,log in r.items():
                    base = r["keep"]
                    self.assertEqual([e["cohort"] for e in log["events"]],[e["cohort"] for e in base["events"]])
                    self.assertEqual(sum(log["counts"]["10"]),sum(base["counts"]["10"]))
                    if label.startswith("live_"):
                        other = r[label.replace("live_","shadow_")]
                        self.assertEqual(log["events"][0],other["events"][0])
                        if family=="tracked":
                            external = original["arms"][label.replace("live_","switch_")]
                            self.assertEqual(log["counts"],external["arrival"]["counts"])
                            self.assertEqual([e["state"] for e in log["events"]],
                                             [e["state"] for e in external["events"] if "edit" in e])
        hallway = clips["vista_new"]["paths"]
        self.assertGreater(hallway["given"]["arms"]["live_coupled_11"]["events"][0]["balance"],0)
        self.assertLess(hallway["tracked"]["arms"]["live_coupled_11"]["events"][0]["balance"],0)
