from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]/"results/s4"


class Transfers(unittest.TestCase):
    def test_interventions_freeze_weights_and_inputs(self):
        changes = {k:0 for k in ("wrong","self","off")}
        wins = {k:[0,0] for k in changes}
        for n in ("bonn","vista","vista_new","vista_b3","meeting"):
            base,cut = [json.loads((ROOT/f"{f}/{n}.json").read_bytes()) for f in ("split","routes")]
            self.assertEqual(base["manifest"],cut["manifest"])
            self.assertEqual(base["train"],cut["train"])
            self.assertEqual(base["arms"]["keep"]["states"],cut["arms"]["keep"]["states"])
            for seed in (11,29,47):
                a = base["arms"][f"physical_split_{seed}"]
                for k in changes:
                    b = cut["arms"][f"{k}_{seed}"]
                    self.assertEqual(a["weights"],b["weights"])
                    self.assertEqual(a["centres"],b["centres"])
                    changes[k] += sum(x!=y for x,y in zip("".join(a["actions"]),"".join(b["actions"]),strict=True))
                    for i,c in enumerate(("arrival","final")):
                        wins[k][i] += int(a[c]["counts"]["10"][1]>b[c]["counts"]["10"][1])
        self.assertEqual(changes,{"wrong":64,"self":28,"off":102})
        self.assertEqual(wins,{"wrong":[11,9],"self":[8,9],"off":[7,10]})
