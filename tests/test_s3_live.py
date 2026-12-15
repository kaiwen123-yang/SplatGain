from pathlib import Path
import json
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]/"results"
ROOMS = ("bonn","vista","vista_new","vista_b3","meeting")


@unittest.skipUnless(torch is not None,"needs PyTorch")
class CommitteeTest(unittest.TestCase):
    def test_one_and_three_votes(self):
        from splatgain.committee import Committee
        from splatgain.cohort import choose

        class Member(torch.nn.Module):
            def __init__(self,action):
                super().__init__()
                self.action = action

            def forward(self,x,c):
                result = x.new_zeros(*c.shape,6,2)
                result[:,0,self.action,0] = 1.
                result[:,1,1,0] = 1.
                return result

        voters = [Member(0),Member(0),Member(1)]
        c = torch.ones(2,48,dtype=torch.long)
        c[1,1] = 0
        for route,expected in (("average",1),("unanimous",0)):
            pred = Committee(voters,route)(torch.zeros(2,48,3,54),c)
            decisions = choose(pred[...,0]-pred[...,1],c)
            self.assertEqual(decisions[0,:2].tolist(),[expected,2])
            self.assertEqual(decisions[1,1],0)


class Receipts(unittest.TestCase):
    def test_all_live_branches_and_veto(self):
        maps = json.loads((ROOT/"s2/maps.json").read_bytes())["clips"]
        frames = 0
        for n in ROOMS:
            base = None
            for folder,size in (("live",22),("committee",9)):
                doc = json.loads((ROOT/f"s3/{folder}/{n}.json").read_bytes())
                self.assertEqual(doc["inputs"],maps[n]["inputs"])
                self.assertEqual(set(doc["fit_rooms"]),set(ROOMS[:4])-{n})
                arms = doc["arms"]
                self.assertEqual(len(arms),size)
                if base is None:
                    base = arms["keep"]
                    frames += len(base["events"])
                for k,v in arms.items():
                    self.assertEqual(v["centres"],base["centres"])
                    for i,(x,y) in enumerate(zip(v["events"],base["events"],strict=True)):
                        self.assertEqual(x["uid"],y["uid"])
                        self.assertEqual(x["points"],y["points"])
                        if i%3!=2:
                            self.assertNotIn("edit",x)
                            continue
                        d = x["edit"]
                        self.assertEqual(d["cohort"],y["edit"]["cohort"])
                        if k.startswith(("switch_","average_","unanimous_")):
                            raw = d["proposed"]
                            self.assertEqual(d["actions"],raw if d["balance"]>0 else raw.replace("6","0"))
                    for clock in ("arrival","final"):
                        for tol in ("5","10"):
                            m = np.array(v[clock]["paired"][tol])
                            np.testing.assert_array_equal(m.sum(0),v[clock]["counts"][tol])
                            np.testing.assert_array_equal(m.sum(1),base[clock]["counts"][tol])
                    self.assertEqual(v["arrival"]["per_view"][-1],v["final"]["per_view"][-1])
        self.assertEqual(frames,114)

    def test_bonn_failure_and_recovery(self):
        for n in ROOMS:
            arms = json.loads((ROOT/f"s3/live/{n}.json").read_bytes())["arms"]
            for s in (11,29,47):
                for net in ("mlp","coupled"):
                    a,b = arms[f"{net}_{s}"],arms[f"switch_{net}_{s}"]
                    self.assertEqual(a["weights"],b["weights"])
                    self.assertEqual(a["events"][2]["edit"]["actions"],b["events"][2]["edit"]["proposed"])
                for clock,tol in (("arrival","10"),("arrival","5"),("final","10")):
                    self.assertGreater(arms[f"switch_mlp_mean_{s}"][clock]["counts"][tol][1],
                                       arms["keep"][clock]["counts"][tol][1])
            if n=="bonn":
                base = arms["keep"]["arrival"]["counts"]["10"][1]
                net = [arms[f"switch_coupled_{s}"]["arrival"]["counts"]["10"][1]-base for s in (11,29,47)]
                self.assertEqual(net,[395,1498,-498])

    def test_original_meeting_results_still_match(self):
        old = json.loads((ROOT/"s2/live_shared.json").read_bytes())["arms"]
        now = json.loads((ROOT/"s3/live/meeting.json").read_bytes())["arms"]
        for k in set(old)&set(now):
            for clock in ("arrival","final"):
                self.assertEqual(old[k][clock]["per_view"],now[k][clock]["per_view"])
