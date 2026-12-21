import unittest
from experiments.handoff_v3u_check import scene_average,run,source
from contextlib import redirect_stdout
from io import StringIO

class Handoff(unittest.TestCase):
    def test_sealed_reference(self):
        log=StringIO()
        with redirect_stdout(log):run(source())
        self.assertIn('Archive arithmetic: PASS',log.getvalue())
        self.assertIn('criteria: NO',log.getvalue())
    def test_swapped_row_is_not_an_independent_repeat(self):
        data=[dict(arm='joint',scene='1_'+s,seed=k,ok10_pct=60.) for s in ['desk','desk2','room','xyz'] for k in ('11','29','47')]
        self.assertEqual(scene_average(data,'joint'),60.)
        data[-1]=data[-2]
        with self.assertRaises(ValueError):scene_average(data,'joint')
