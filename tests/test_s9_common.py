import tempfile
import unittest
from pathlib import Path

from experiments.s9_common import COUNTS, ROOT, assemble, load, validate, write


class CommonScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = assemble(ROOT/"results")
        cls.by_key = {(r["room"], r["clock"], r["arm"]): r for r in cls.rows}

    def test_rebuild_and_no_overwrite(self):
        self.assertEqual(len(self.rows), 264)
        self.assertEqual(len(self.by_key), len(self.rows))
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/"common.csv"
            write(self.rows, dest)
            self.assertEqual(dest.read_bytes(), (ROOT/"results/s9/common.csv").read_bytes())
            with self.assertRaises(FileExistsError):
                write(self.rows, dest)

    def test_four_rooms_only_and_bonn_separate(self):
        for arm, delta10, delta5, delta2, db in (
            ("strong", 42211, 49759, 86407, "-0.430334"),
            ("fixed_middle2_11", 11407, 10241, 29393, "-0.542447"),
            ("branch", -82426, -189608, -517862, "-0.416742"),
            ("reset", -801, -8391, -2392, "-0.006321"),
            ("handoff", -1, -6292, 10557, "-0.021552"),
        ):
            r = self.by_key["vista4", "final", arm]
            self.assertEqual((r["queries"], r["all_rays"], r["edge_rays"], r["obj_rays"]),
                             (30, 9076414, 215238, 209772))
            self.assertEqual((r["delta_all_ok10"], r["delta_all_ok5"], r["delta_all_ok2"],
                              r["delta_obj_psnr_db"]), (delta10, delta5, delta2, db))
            self.assertEqual(self.by_key["bonn", "final", arm]["delta_obj_ok10"], "")
        for arm in ("handoff", "reset"):
            self.assertEqual(self.by_key["bonn", "final", arm]["delta_all_ok10"], 2428)
        self.assertEqual(self.by_key["vista4", "arrival", "branch"]["delta_all_ok10"], 15481)

    def test_mismatched_support_and_control(self):
        r = dict(channels=3, all_rays=1, edge_rays=1, obj_rays=1,
                 sse=0.6, all_sse=0.6, obj_sse=0.6, edge_sse=0.6)
        r.update(dict.fromkeys(COUNTS, 0))
        keep = ("vista", "0004", "arrival", "keep")
        standard = (*keep[:3], "standard")
        for key, value in (("obj_rays", 0), ("all_ok5", 1), ("sse", 0.600001)):
            with self.assertRaises(ValueError):
                validate({keep: r, standard: {**r, key: value}})

    def test_missing_and_duplicate(self):
        file = ROOT/"results/s8/transfer_vista.csv"
        lines = file.read_text(encoding="utf8").splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)/file.name
            for content in (lines[:-1], lines+[lines[1]]):
                tmp.write_text("".join(content), encoding="utf8")
                with self.assertRaises(ValueError):
                    load(tmp, {}, ("vista",), ("handoff", "veto"))
