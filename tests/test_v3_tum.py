import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from splatgain.v3.tum import associate, role, timestamps, poses, pairs
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool, legacy


class DevelopmentChecks(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(associate([.001,.01],[.009]),{.01:.009})
        self.assertEqual(associate([0],[.02]),{})
        with self.assertRaises(ValueError):
            associate([],[],0)

    def test_loader_without_poses(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for key in ("rgb","depth"):
                (p/(key+".txt")).write_text("# stamp\n1 "+key+"/a.png\n")
            data,meta = pairs(p)
            self.assertEqual(meta["pairs"],1)
            self.assertIn("5000",data[0][2])
            (p/"rgb.txt").write_text("1 ../outside.png")
            with self.assertRaises(ValueError):
                pairs(p)
            (p/"rgb.txt").write_text("1 a\n1 b")
            with self.assertRaises(ValueError):
                timestamps(p/"rgb.txt",1)

    def test_reference(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"groundtruth.txt").write_text("1 1 2 3 0 0 0 1\n")
            T = poses(p,[1.01])[1.01]
            np.testing.assert_allclose(T[:3,3],[1,2,3])
            np.testing.assert_allclose(T[:3,:3],np.eye(3))

    def test_drop_every_ambiguous_reference_without_changing_sensors(self):
        from splatgain.v3.tum import reference_rows
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root/'groundtruth.txt'
            lines = "1 1 2 3 0 0 0 1\n2 1 2 3 0 0 0 1\n1 2 2 3 0 0 0 1\n"
            f.write_text(lines)
            valid, conflicts = reference_rows(root)
            self.assertEqual(list(valid), [2.])
            self.assertEqual([n for n, _ in conflicts[1.]], [1, 3])
            self.assertEqual(list(poses(root, [1., 2.])), [2.])
            with self.assertRaises(ValueError):
                timestamps(f, 7)
            self.assertEqual(f.read_text(), lines)

    def test_no_queries_in_tracking(self):
        packets = [(i,i+.001,"") for i in range(80)]
        rows = [dict(index=i,rgb_time=i,depth_time=d,T_wc="") for i,d,_ in packets]
        self.assertEqual(verify_track(packets,[r for r in rows if role(r["index"],40)=="sensor"]),{})
        with self.assertRaises(ValueError):
            verify_track(packets,rows)

    def test_psnr_support(self):
        data = [dict(channels=6,all_rays=1,sse=.6,all_sse=.03,
                     all_ok10=1,all_ok5=0,all_ok2=0,all_miss=0,all_near=0)]
        r = pool(data)
        self.assertAlmostEqual(r["psnr_db"],10)
        self.assertAlmostEqual(r["depth_valid_psnr_db"],20)
        self.assertEqual([round(r["psnr_db"],2) for r in legacy()],[15.92,18.83])

    def test_gate_composes_from_last_accepted_anchor(self):
        from experiments.v3_tum_guard import combine
        def pose(x):
            T = np.eye(4)
            T[0,3] = x
            return T
        a = {k:pose(x) for k,x in [(0,0),(8,1),(9,1.5),(16,2)]}
        b = {k:pose(x) for k,x in [(0,0),(8,1.4),(9,1.9),(16,2.41)]}
        stamps = {0:"origin",8:"keyframe",9:"accepted",16:"keyframe"}
        track, decisions = combine(a,b,stamps)
        self.assertEqual([r["accepted"] for r in decisions],[0,1])
        self.assertAlmostEqual(track[9][0,3],1.5)
        self.assertAlmostEqual(track[16][0,3],2.01)

    def test_guard_rejects_unpaired_track(self):
        from experiments.v3_tum_guard import combine
        with self.assertRaises(ValueError):
            combine({0:np.eye(4)},{},{0:"origin"})

    def test_measured_pairs(self):
        from experiments.s9_report import ROOT, read
        path = ROOT/"results/v3/tum"
        tab = read(path/"mapping.csv")
        self.assertEqual(len(tab),12)
        for scene,n in [("xyz",19),("desk",14)]:
            reference = None
            for mode in ("supplied","40_map","kf_map","guard"):
                scores = read(path/f"{scene}_{mode}_scores.csv")
                self.assertEqual(len(scores),n*2)
                frames = read(path/f"{scene}_{mode}_frames.csv")
                self.assertTrue(all(int(f["index"])%8==0 and f["integrated"]=="1" for f in frames))
                check = [(r["index"],r["rgb_time"],r["all_rays"],r["clock"]) for r in scores]
                if reference is None:
                    reference = check
                self.assertEqual(check,reference)
                self.assertTrue(all(role(int(r["index"]),40)=="query" for r in scores))
                for c in ("arrival","final"):
                    block = [r for r in scores if r["clock"]==c]
                    if c=="arrival":
                        self.assertTrue(all(float(r["last_map_time"])<float(r["rgb_time"]) for r in block))
                    label = {"40_map":"adjacent","kf_map":"keyframe8"}.get(mode,mode)
                    check_rows = read(path/f"{scene}_guard_mapping.csv") if mode=="guard" else tab
                    row, = [r for r in check_rows if r["clock"]==c and r["scene"]==scene and r["mode"]==label]
                    for k,v in pool(block).items():
                        self.assertAlmostEqual(float(row[k]),v)
