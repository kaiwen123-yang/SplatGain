import csv
import json
from pathlib import Path
import unittest
import numpy as np

from experiments.s6_table import HEAD,S6,TIMED,ROOMS,read,rows
from experiments.s6_dashboard import collect,PANELS


class Final(unittest.TestCase):
    def test_full_room_repeat_and_supplement(self):
        from hashlib import sha256
        a,b = [read(S6,part,"vista_new") for part in ("follow47","sensitivity")]
        self.assertEqual(a["arms"],b["arms"])
        self.assertEqual(a["orders"],b["orders"])
        for n in ROOMS[:4]:
            report = read(S6,"paired2",n)
            self.assertEqual(len(report["arms"]),9)
            source = read(S6,"cap",n)["arms"]
            for k,h in report["source"].items():
                self.assertEqual(h,sha256((S6/k/(n+".json")).read_bytes()).hexdigest())
            for k,data in report["arms"].items():
                for t in ("arrival","final"):
                    m = data[t][0]
                    self.assertEqual(m[1]+m[7],m[8])
                    self.assertEqual(m[8],source[k][t]["counts"]["10"][1]-source["keep"][t]["counts"]["10"][1])

    def test_clocks_and_identities(self):
        for part in TIMED:
            for room in ROOMS:
                doc = read(S6,part,room)
                self.assertEqual(doc["orders"][0],doc["orders"][1][::-1])
                ref = doc["arms"]["keep"]
                for key,log in doc["arms"].items():
                    self.assertEqual(log["centres"],ref["centres"])
                    self.assertEqual(log["arrival"]["per_view"][-1],log["final"]["per_view"][-1])
                    for stage in ("arrival","final"):
                        for tol in ("5","10"):
                            q = np.asarray(log[stage]["paired"][tol])
                            np.testing.assert_array_equal(q.sum(1),ref[stage]["counts"][tol])
                            np.testing.assert_array_equal(q.sum(0),log[stage]["counts"][tol])
                    if key not in ("keep","strong"):
                        self.assertEqual(len(log["events"]),len(ref["events"]))
                        if part.startswith("budget"):
                            name = key.rsplit("_",1)[0]
                            src = {"call":"primary","matched":"primary","local_tier":"primary",
                                   "local_cap2":"cap","fixed_cap2":"duration","fixed_mlp_cap2":"cap",
                                   "hurdle_cap2":"cap_gate","hurdle_mlp_cap2":"cap_gate"}[name]
                            self.assertEqual(log,read(S6,src,room)["arms"][key])
                        elif key.startswith("fixed_middle2_"):
                            self.assertEqual(log,read(S6,"cap",room)["arms"][key])
                    for j,trial in enumerate(doc["deadlines"][key]):
                        elapsed = doc["timing"][key][j]["elapsed"]
                        self.assertEqual(len(elapsed),len(ref["events"])*3)
                        for p in (100,150):
                            completion = []
                            end = 0.
                            for i,t in enumerate(elapsed):
                                end = max(end,p*i)+t
                                completion.append(end)
                            d = trial[str(p)]
                            for i,(k,r) in enumerate(zip(d["latest"],d["per_view"],strict=True)):
                                valid = [j for j,t in enumerate(completion) if t<=3*(i+1)*p and j<=3*i+2]
                                self.assertEqual(k,max(valid,default=-1))
                                if k==3*i+2:
                                    self.assertEqual(r,log["arrival"]["per_view"][i][1:3])
                                if k<0:
                                    self.assertEqual(r,[0,0])
                            np.testing.assert_array_equal(np.sum(d["per_view"],0),d["correct"])

    def test_table(self):
        with (S6/"summary.csv").open(encoding="utf8",newline="") as f:
            it = csv.reader(f)
            self.assertEqual(next(it),list(HEAD))
            unique = set()
            for row,v in zip(it,rows(),strict=True):
                self.assertEqual(row,list(map(str,v)))
                key = (*row[:5],*row[16:18])
                self.assertNotIn(key,unique)
                unique.add(key)
                self.assertTrue(0<=v[9]<=v[6]<=v[5])
        self.assertEqual(len(unique),4440)

    def test_reader(self):
        template = (Path(__file__).resolve().parents[1]/"experiments/s6_dashboard.html").read_text(encoding="utf8")
        data = collect(S6/"summary.csv")
        self.assertEqual(len(data),4)
        for p,config in zip(data,PANELS,strict=True):
            self.assertEqual(len(p["models"]),len(config[2]))
            for m in p["models"]:
                for v in m["values"].values():
                    self.assertEqual(np.asarray(v).shape,(3,5,3))
        raw = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        self.assertEqual(template.replace("__DATA__",raw),(S6/"compare.html").read_text(encoding="utf8"))

    def test_opportunity_signs(self):
        d = json.loads((S6/"ceiling.json").read_bytes())["clips"]
        for v in d.values():
            for model in v.values():
                for row in model.values():
                    b,h,p,m,t = row["stats"]
                    np.testing.assert_array_equal(np.add(p,m),t)
                    self.assertTrue(np.all(np.add(b,h)<=row["count"]))
                score = sum(model["oracle"]["stats"][-1])
                for k in ("fixed","fixed_random","sparse","no_price"):
                    self.assertGreaterEqual(score,sum(model[k]["stats"][-1]))
