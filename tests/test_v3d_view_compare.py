import unittest

from experiments.v3b_report import read
from experiments.v3d_verify import BASE
from experiments.v3d_view_compare import collect, compare


class ViewComparison(unittest.TestCase):
    def test_complete_pairing_and_published_counts(self):
        views, summary = collect()
        total = summary[-1]
        self.assertEqual((total['queries'], total['scored'], total['no_reference']), (305, 287, 18))
        self.assertEqual((total['rgb_sg_ok2_go'], total['rgb_go_ok2_sg']), (9, 59))
        self.assertEqual({v['scene'] for v in views if v['status'] == 'no_reference'}, {'2_desk'})
        for name, rows in [('counts', summary), ('paired_views', views)]:
            stored = read(BASE / 'comparison' / (name + '.csv'))
            for computed, actual in zip(rows, stored, strict=True):
                self.assertEqual(set(computed), {k for k, v in actual.items() if v})
                for key, value in computed.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(actual[key]))
                    else:
                        self.assertEqual(str(value), actual[key])

    def test_equal_coverage_different_geometry(self):
        source = read(BASE / '2_desk' / 'views.csv')
        sg, go = [r for r in source if r['mode'] == 'depth' and r['index'] == '1679']
        row = compare('2_desk', sg, go)
        self.assertEqual((row['rgb'], row['geometry2']), ('sg', 'go'))
        self.assertEqual((row['sg_miss_pct'], row['go_miss_pct']), (0, 0))
        self.assertLess(row['sg_hit_l1_cm'], row['go_hit_l1_cm'])
        self.assertLess(row['sg_ok5_pct'], row['go_ok5_pct'])
        self.assertGreater(row['sg_ok10_pct'], row['go_ok10_pct'])
        tied = compare('2_desk', sg, sg)
        self.assertEqual((tied['rgb'], tied['geometry2']), ('mixed', 'tie'))
        for change in [dict(valid='1'), dict(index='2'), dict(status='no_reference'),
                       dict(channels='1'), dict(miss='1')]:
            with self.assertRaises(ValueError):
                compare('2_desk', sg, dict(go, **change))
