import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest

from experiments.s8_external import align
from experiments.s8_trace_build import inclusive, REV

ROOT = Path(__file__).resolve().parents[1]


class TraceTests(unittest.TestCase):
    def test_order_identity_and_drop(self):
        self.assertEqual(align([1000,5000],"SG8 RETURN 1000 1000\nSG8 COUNT 1000 1\nSG8 DROP 5000 0",1),
                         ([0],[1]))
        for log in ("SG8 RETURN 1000 1000\nSG8 COUNT 1000 1", "SG8 DROP 1000 0\nSG8 DROP 1000 0",
                    "SG8 RETURN 1000 5000\nSG8 COUNT 1000 1\nSG8 DROP 5000 0"):
            with self.assertRaises(ValueError):
                align([1000,5000],log,1)

    def test_reversed_integrations_are_not_a_valid_replay(self):
        log = ("SG8 RETURN 5000 5000\nSG8 COUNT 5000 1\n"
               "SG8 RETURN 1000 1000\nSG8 COUNT 1000 2")
        with self.assertRaisesRegex(ValueError, "unreconciled trace"):
            align([1000, 5000], log, 2)

    def test_lookahead_only(self):
        line = "mapping_cam_it->second.front().timeStamp >= currentStateUpdate.timestamp"
        self.assertEqual(inclusive(line+"\nother>=time"),line.replace(">=",">")+"\nother>=time")
        with self.assertRaises(ValueError):
            inclusive(line+"\n"+line)

    def test_replayed_integrations_and_maps(self):
        folder = ROOT/"results/s8"
        original = json.loads((ROOT/"results/s0/geometry.json").read_bytes())["clips"]
        with (folder/"external_geometry.csv").open(encoding="utf8") as f:
            table = {(r["run"],r["room"],r["mode"]):r for r in csv.DictReader(f)}
        self.assertEqual(len(table),48)
        builds = []
        for trial,count in zip("bcdefg",[184,185,188,188,192,192],strict=True):
            docs = json.loads((folder/f"external_{trial}.json").read_bytes())
            self.assertEqual(len(docs),8)
            self.assertEqual(sum(len(r["integrated"]) for r in docs),count)
            self.assertEqual(len({r["binary"] for r in docs}),1)
            builds.append(docs[0]["binary"])
            for r in docs:
                source = original[r["room"]]["receipt"]
                self.assertEqual((r["manifest"],r["source"]),(source["manifest"],REV))
                self.assertEqual(sha256("".join(source["inputs"]).encode()).hexdigest(),r["input_digest"])
                self.assertEqual(r["integrated"]+r["shutdown"],r["given"])
                if trial in "defg":
                    self.assertEqual(r["drain"][2],0)
                q = table[trial,r["room"],r["mode"]]
                self.assertEqual(int(q["points"]),r["points"])
                self.assertEqual(int(q["integrated"]),len(r["integrated"]))
                self.assertEqual(sum(int(q[k]) for k in ("correct10","near","far","miss")),int(q["valid"]))
                self.assertLessEqual(int(q["correct5"]),int(q["correct10"]))
        self.assertEqual(len(set(builds)),3)
        self.assertEqual(builds[::2],builds[1::2])
