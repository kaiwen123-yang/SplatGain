import unittest
from experiments.v3_systems import aggregate, joint, paired_support, read


class PairedSystems(unittest.TestCase):
    def test_full_matrix(self):
        data, macro, contrast = aggregate()
        self.assertEqual((len(data), len(contrast), len(macro)), (13, 91, 13))
        self.assertEqual(len(read('coupled/queries.csv')), 1220)
        for raw, bounded in [('bench/queries.csv', 'bench/bounded_queries.csv')]:
            def key(r):
                return (r['sequence'], r['arm'].removesuffix('_bounded'), r['index'])
            old, new = [{key(v): v for v in read(path)} for path in (raw, bounded)]
            self.assertEqual(len(old), 2745)
            self.assertEqual(set(old), set(new))
            for k, r in old.items():
                for f in ('status','valid','edge','channels','points'):
                    self.assertEqual(r[f], new[k][f])
        for row in read('coupled/provenance.csv'):
            self.assertEqual(int(row['step']), 32)
            self.assertNotEqual(row['input_sha'], row['output_sha'])

    def test_joint_support(self):
        rows = joint()
        self.assertEqual({r['code'] for r in rows}, {'J'+str(i) for i in range(10)} | {'LM','Adam-8'})
        self.assertTrue(all(r['clock']=='latest_visible' for r in rows if r['code']=='J9'))
        common = paired_support(['coupled/support_'+k+'.csv' for k in ('front','desk','office')])
        self.assertEqual(sum(r['scored'] for r in common), 287)
        post, pre = read('coupled/queries.csv'), read('bench/bounded_queries.csv')
        for row in common:
            def total(records, name):
                return sum(int(r['ok2']) for r in records if r['sequence']=='rgbd_dataset_freiburg'+row['scene']
                           and r['arm']==name and r['status']=='ok')
            self.assertEqual(total(post,'C7_D5') - total(pre,'C7_bounded'),
                             row['net2_on_common'] + row['net2_from_coverage'])
