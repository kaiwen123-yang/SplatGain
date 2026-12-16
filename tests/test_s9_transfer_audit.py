import unittest

from experiments.s9_transfer_audit import audit, ROOT
from experiments.s9_report import read, index, pool


class Transfer(unittest.TestCase):
    def test_archived_endpoints(self):
        rows = audit(ROOT/"results/s8")
        saved = read(ROOT/"results/s9/transfer.csv")
        self.assertEqual(saved,[{k:str(v) for k,v in row.items()} for row in rows])
        self.assertEqual(len(rows),38)
        for r in rows:
            for cm in ("2","5","10"):
                self.assertEqual(sum(r[k+cm] for k in ("continuous","births","interaction")),
                                 r["branch_seq"+cm])
        self.assertEqual(sum(r["single_handoff10"] for r in rows),-11284)
        self.assertEqual(sum(r["refresh_branch_seq10"] for r in rows),13)
        self.assertEqual(sum(r["early10"]>0 and r["late10"]<0 for r in rows),16)

    def test_report_rejects_bad_groups(self):
        for cases in ([{"x":"a"},{"x":"a"}], [], [{"x":"b"}]):
            with self.assertRaises(ValueError):
                index(cases,("x",),{("a",)})

    def test_object_missing_is_not_zero(self):
        a = read(ROOT/"results/s8/repeated_bonn.csv")[0]
        r = pool("standard","bonn","arrival",[(a,a)])
        self.assertEqual(r["all_far"],0)
        self.assertEqual(r["psnr_db"],0)
        self.assertEqual(r["obj_ok10"],"")
        self.assertEqual(r["obj_psnr_db"],"")
