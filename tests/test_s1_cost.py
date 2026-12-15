"""Independent checks of execution order, denominators and frozen receipts."""
import itertools
import json
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parents[1]/"results/s1"


def read(name):
    return json.loads((RESULTS/name).read_text(encoding="utf8"))


class CostChecks(unittest.TestCase):
    def test_order(self):
        data = read("cost.json")
        self.assertEqual(data["labels"],{"A":"full48","B":"full3072","C":"fixed3072"})
        self.assertEqual([r["arm"] for r in data["warmup"]],list("ABC"))
        observed = ["".join(r["arm"] for r in seq) for seq in data["runs"]]
        self.assertEqual(observed, data["orders"])
        for a,b in itertools.combinations("ABC",2):
            self.assertEqual([k for k in "".join(observed) if k in (a,b)],[a,b,b,a,b,a,a,b])

    def test_states_and_times(self):
        data = read("cost.json")
        full = read("hires.json")["clips"]
        den = read("density.json")["clips"]
        fixed = read("lattice/fixed3072.json")["clips"]
        for row in data["warmup"]+list(itertools.chain.from_iterable(data["runs"])):
            self.assertEqual(set(row["scenes"]),set(full))
            self.assertEqual(row["total"]["n"],96)
            for name,x in row["scenes"].items():
                ref = dict(A=full[name],B=den[name]["budgets"]["3072"],C=fixed[name])[row["arm"]]
                self.assertEqual(x["state"],ref["state"])
                self.assertEqual(x["points"],ref["points"])
                self.assertEqual(x["n"],len(full[name]["inputs"]))
            for k in ("wall_ms","cpu_ms"):
                self.assertGreater(row["total"][k],0.)
                self.assertAlmostEqual(row["total"][k],sum(v[k] for v in row["scenes"].values()))


if __name__=="__main__":
    unittest.main()
