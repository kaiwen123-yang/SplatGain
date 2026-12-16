from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from time import monotonic
from experiments.v3_board_run import rail, sample, summarize


class Monitor(unittest.TestCase):
    def test_no_energy_if_gaps_or_unknown_rail(self):
        rows = [dict(t=0., power_w=10.), dict(t=1., power_w=20.), dict(t=7., power_w=30.)]
        r = summarize(rows, 1.)
        self.assertEqual((r['measured_s'], r['observed_j']), (1., 15.))
        self.assertIsNone(r['complete_j'])
        self.assertEqual(summarize(rows[:2], 1.)['complete_j'], 15.)
        self.assertIsNone(summarize([dict(t=0, power_w='')], 1.)['observed_j'])

    def test_read_rail_by_label_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root/'hwmon3'
            d.mkdir()
            for n, value in [('in2_label','VDD_IN'), ('in2_input','5000'), ('curr2_input','3000'),
                             ('temp','43200'), ('mem','MemAvailable: 345 kB')]:
                (d/n).write_text(value)
            values = sample(rail(root), monotonic(), [d/'temp'], d/'mem')
            self.assertEqual([values[k] for k in ('free_kib','power_w','hottest_c')], [345, 15., 43.2])
            (d/'in2_label').write_text('unrelated')
            self.assertIsNone(rail(root))
