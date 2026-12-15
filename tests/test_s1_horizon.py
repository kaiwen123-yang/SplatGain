import json
from pathlib import Path
import unittest
import numpy as np


class HorizonReadback(unittest.TestCase):
    def test_same_query_and_first_four_writes(self):
        folder = Path(__file__).resolve().parents[1]/"results"/"s1"
        def clips(name):
            return json.loads((folder/(name+".json")).read_text(encoding="utf8"))["clips"]
        gate,delay,run = map(clips,("gate","delay","horizon"))
        self.assertEqual(len(run),3)
        for key,rows in run.items():
            self.assertEqual(len(rows),len(delay[key]))
            for i,row in enumerate(rows):
                self.assertEqual(row["query"],delay[key][i]["query"])
                self.assertEqual(row["n"],3*(i+1))
                self.assertEqual({int(k) for k in row if k.isdigit()},
                                 {k for k in [1,4,7,13,19,25,31] if k<row["n"]})
                for k in [s for s in row if s.isdigit() or s=="all"]:
                    for cm in ("10","5"):
                        a = np.array(row[k]["scores"]["full_"+cm])
                        base = gate[key]["prefix"][i][cm]["full"]
                        np.testing.assert_array_equal(a.sum(1),base["top36_fill"]["states"])
                        if k=="1":
                            ref = delay[key][i]["immediate"][cm]
                        elif k=="4":
                            ref = delay[key][i-1]["new"][cm]["total"]
                        elif k=="all":
                            ref = base["interaction_fill"]
                        else:
                            continue
                        np.testing.assert_array_equal(a.sum(0),ref["states"])
                        self.assertEqual(a[:,1].sum()-a[1,1],ref["gain"])
                        self.assertEqual(a[1,:].sum()-a[1,1],ref["harm"])
