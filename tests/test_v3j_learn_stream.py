"""Reject unmatched timelines, invalid interventions and unbalanced terminal scores."""
import unittest

try:
    import torch
    from experiments.v3j_learn_stream_report import check_events, paired, summarize
except ModuleNotFoundError as exc:
    if exc.name not in ('torch','scipy','cv2','PIL'):
        raise
    torch = None


@unittest.skipIf(torch is None,'requires PyTorch and RGB-D dependencies')
class TestPersistent(unittest.TestCase):
    def test_edit_accounting(self):
        a = dict(index='0', integrated='1', sites=0, eligible=0, edits=0, restore=0,
                 narrow=0, broaden=0, refit=0, changed_vs_direct=0, points=300)
        b = dict(a,index='8', sites=204, eligible=32, edits=64, restore=4,
                 narrow=16, broaden=40, refit=4, changed_vs_direct=10, points=420)
        ref = [a,b]
        check_events(ref,ref,420,'joint')
        for key, value in [('index','16'),('eligible',3),('edits',63),('narrow',15),('changed_vs_direct',129)]:
            self.assertRaises(ValueError,check_events,[a,dict(b,**{key:value})],ref,420,'joint')
        for arm in ('direct','expand','disable_undo','direct_no_undo'):
            self.assertRaises(ValueError,check_events,ref,ref,420,arm)
        self.assertRaises(ValueError,summarize,[],['joint'])


if __name__=='__main__':
    unittest.main()
