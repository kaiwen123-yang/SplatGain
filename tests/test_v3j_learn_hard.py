"""Check the public per-window audit without requiring PyTorch or RGB-D inputs."""
from pathlib import Path
import unittest

from experiments.v3j_learn_hard_report import read, verify


class TestHardAudit(unittest.TestCase):
    def test_equal_actions_and_historical_replay(self):
        root = Path(__file__).resolve().parents[1]/'results'
        rows = read(root/'v3j/learn/hard_detail.csv')
        self.assertEqual(len(rows), 3069)
        for scene in ('desk','xyz'):
            old = {(int(r['index']), int(r['magnitude_mm']), int(r['seed'])):r
                   for r in read(root/f'v3i/learn/{scene}.csv') if r['arm']=='joint'}
            for i, mm in sorted({(i,mm) for i,mm,_ in old}):
                group = [r for r in rows if r['scene']==scene and
                         (int(r['index']),int(r['magnitude_mm']))==(i,mm)]
                verify(group, old, scene, i, mm)
                self.assertRaises(ValueError, verify, group[:-1], old, scene, i, mm)
                wrong = [dict(r, edited='63', keep='141') if r['arm']=='joint' else r for r in group]
                self.assertRaises(ValueError, verify, wrong, old, scene, i, mm)
                wrong = [dict(r, gain_sum='0') if r['arm']=='v3i' else r for r in group]
                if any(r['arm']=='v3i' and float(r['gain_sum']) for r in group):
                    self.assertRaises(ValueError, verify, wrong, old, scene, i, mm)


if __name__ == '__main__':
    unittest.main()
