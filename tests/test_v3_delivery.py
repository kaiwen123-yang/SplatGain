import unittest
from threading import Event
from splatgain.v3.delivery import Publisher


class Publication(unittest.TestCase):
    def test_deadline_age_and_missed_denominator(self):
        from experiments.v3_deadline import account
        s = dict(budget_ms=250, rendered=1, scheduled=3, requested=1, on_time=1, queries=2)
        jobs = [dict(index=8, status='delivered', due_ms=100., available_ms=180.)]
        a = dict(index=9, source=8, age_ms=90., ready_margin_ms=10., status='ok', refined=0,
                 valid=4, ok2=2, ok5=3, ok10=4, miss=0, l1_sum_m=.1)
        b = dict(a, index=16, age_ms=500., ready_margin_ms=420.)
        _, stats = account(s, jobs, [a, b])
        self.assertEqual(stats['fresh_queries'], 1)
        self.assertEqual(stats['fresh_ok2_pct'], 25.)
        self.assertEqual(stats['fresh_miss_pct'], 50.)
        self.assertAlmostEqual(stats['on_time_pct'], 100/3)
        self.assertAlmostEqual(stats['fresh_l1_miss1m_cm'], 51.25)

    def test_shed_packet_is_not_a_pose(self):
        from experiments.v3_delivery_report import distinguish_latency
        rows = [dict(latency_ms=5, accepted=1), dict(latency_ms=95, accepted=0)]
        summary = {}
        distinguish_latency(summary, rows)
        self.assertEqual(summary['handling_p50_ms'], 50.)
        self.assertEqual(summary['tracked_p50_ms'], 5.)

    def test_busy_and_stale(self):
        p = Publisher('initial')
        gate = Event()
        try:
            p.begin(8)
            p.publish(8, 'base')
            def delayed():
                gate.wait()
                return dict(status=p.claim(8, 'invalid', 1, float('inf')))
            self.assertTrue(p.submit('edit', 8, 0., delayed))
            self.assertFalse(p.submit('edit', 8, 0., delayed))
            self.assertEqual(p.begin(16), ('base', None))
            p.publish(16, 'fresh')
        finally:
            gate.set()
            p.finish()
        self.assertEqual([r['status'] for r in p.events], ['stale', 'busy'])
        self.assertEqual(p.state, 'fresh')

    def test_expiration_and_snapshot_isolation(self):
        p = Publisher(None)
        try:
            p.begin(0)
            p.publish(0, 'raw')
            self.assertEqual(p.claim(0, 'late', 1, -1.), 'expired')
            self.assertEqual(p.claim(0, 'new', 2, float('inf')), 'committed')
            p.render(0., lambda x: dict(rendered=x))
            self.assertEqual(p.begin(8), ('new', 2))
            p.publish(8, 'newer')
            with self.assertRaises(ValueError):
                p.publish(0, 'bad')
            with self.assertRaises(ValueError):
                p.begin(8)
        finally:
            p.finish()
        self.assertIsNone(p.visible(-1.))
        self.assertEqual(p.visible(float('inf'))[1:], (0, True, 'new'))
        self.assertEqual(p.events[0]['rendered'], 'new')

    def test_worker_errors_are_fatal(self):
        p = Publisher(None)
        p.submit('render', 0, 0, lambda: 1/0)
        with self.assertRaises(ZeroDivisionError):
            p.finish()
