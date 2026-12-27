import csv
from io import StringIO
import unittest

from experiments.field_evidence import HEADER, validate, cases


class NumericalOnly(unittest.TestCase):
    def example(self,**override):
        items={key:0 for key in HEADER}
        items.update(index=39,valid=7,hit=5,common=5,edge=2,ok2=2,ok5=3,ok10=4,ok20=5,ok50=5,ok100=5,
                     close=1,distant=0,miss=2,edge2=1,edge5=1,edge10=2,channels=921600,near=7,
                     near_ok10=4,near_hit=5,sse=7000,ssim=.8,lpips=.2)
        items.update(override)
        stream=StringIO()
        writer=csv.DictWriter(stream,list(items))
        writer.writeheader()
        writer.writerow(items)
        return stream.getvalue().encode()

    def test_reject_wrong_input_phase_and_private_columns(self):
        case=lambda raw:validate(raw,"tum","1_desk",{})
        self.assertEqual(case(self.example())["views"],1)
        for bad in (dict(index=40),dict(index=4),dict(ssim="nan"),dict(lpips="abc"),
                    dict(trajectory=9),dict(near=8),dict(miss=3),dict(channels=480)):
            with self.assertRaises((AssertionError,ValueError)):
                case(self.example(**bad))

    def test_only_registered_public_fields(self):
        data=list(cases())
        self.assertEqual(len(data),1649)
        self.assertEqual(len({p for p,_,_,_ in data}),len(data))
        self.assertEqual({d for _,d,_,_ in data},{"tum","eth3d","synthetic"})
        for logical,ds,scene,report in data:
            self.assertNotIn("aperture",logical)
            self.assertNotIn("protected",logical)
            self.assertNotIn("corridor",logical)
