import unittest
import tempfile
from pathlib import Path
from hashlib import sha256
import struct
import json
from experiments.sgnet_check import registry,length,inspect,verify_field


class NativeAssets(unittest.TestCase):
    def test_metadata(self):
        rows=registry()
        self.assertEqual(len(rows),10)
        self.assertEqual(sum(int(r["bytes"]) for r in rows.values()),854189712)
        for name,q in rows.items():
            self.assertEqual(length(int(q["channels"])),(int(q["parameters"]),int(q["bytes"])))
            with self.assertRaises(ValueError):
                inspect(name,b"short",rows)
        with self.assertRaises(ValueError):
            inspect("invalid.sgnet",b"",rows)

    def test_result_binds_camera_and_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"result").mkdir()
            (p/"input/mav0").mkdir(parents=True)
            camera=b"0"*64
            original=b"first\n"
            raw=b"SGAX16V1"+struct.pack("<Q",1)+bytes(24+16)
            raw+=sha256(raw).digest()
            model=registry()["au_joint_11.sgnet"]["export"]
            (p/"result/field.sg16").write_bytes(raw)
            (p/"result/poses.f32").write_bytes(camera)
            (p/"input/mav0/gt_trajectory.csv").write_bytes(original)
            (p/"tracking.json").write_text(json.dumps(dict(writes=1,scheduled=1)))
            (p/"mapping.json").write_text(json.dumps(dict(writes=1,points=1,output_bytes=len(raw),model=model,
                   pose_sha=sha256(camera).hexdigest(),camera=sha256(original).hexdigest(),map_id=sha256(raw).hexdigest())))
            self.assertEqual(verify_field(p,dict(sha256=model))["points"],1)
            for path in (p/"result/field.sg16",p/"result/poses.f32",p/"input/mav0/gt_trajectory.csv"):
                before=path.read_bytes()
                path.write_bytes(b"F"+before[1:])
                with self.assertRaises(ValueError):
                    verify_field(p,dict(sha256=model))
                path.write_bytes(before)


if __name__=="__main__":
    unittest.main()
