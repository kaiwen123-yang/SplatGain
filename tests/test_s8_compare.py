import unittest
from pathlib import Path
from experiments.s8_compare import assemble, build


class Dashboard(unittest.TestCase):
    def test_offline_result_is_reproducible(self):
        folder = Path(__file__).resolve().parents[1]/"results/s8"
        page = build(folder)
        self.assertEqual(page,(folder/"compare.html").read_text(encoding="utf8"))
        self.assertNotIn("__RESULTS__",page)
        self.assertNotIn("https://",page)
        self.assertNotIn("file://",page)

    def test_intervention_clock_and_units(self):
        obj = assemble(Path(__file__).resolve().parents[1]/"results/s8")
        def total(mode,arm,key):
            idx = obj["keys"].index(key)
            return [sum(x[mode][arm][i][idx]-x[mode]["standard"][i][idx]
                        for x in obj["views"] if x[mode][arm][i][idx] is not None)
                    for i in range(2)]
        self.assertEqual(total("repeated","branch","all_ok10"),[18613,-76336])
        self.assertEqual(total("single","branch","all_ok10"),[3439,-10356])
        self.assertEqual(total("single","reset","all_ok10"),[3439,928])
        self.assertEqual(total("repeated","handoff","all_ok5"),[3728,-5689])
        self.assertEqual(total("repeated","branch","obj_ok10"),[-676,-378])
