import unittest
from threading import Event
from splatgain.v3.delivery import Publisher


class Publication(unittest.TestCase):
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
