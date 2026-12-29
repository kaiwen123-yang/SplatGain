import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from splatgain.v7_stream import checked_stream,execute


class Stream(unittest.TestCase):
    def test_coarse_schedule(self):
        with tempfile.TemporaryDirectory()as d:
            f=Path(d)/"samples"
            payload=bytes([49])*160*120*5*7
            head=struct.pack("<4I",0x53474337,160,120,7)
            f.write_bytes(head+payload)
            self.assertEqual(checked_stream(f,7),hashlib.sha256(payload).hexdigest())
            with self.assertRaises(ValueError):
                checked_stream(f,8)
            for data in (payload[:-1],payload+b"x",b""):
                f.write_bytes(head+data)
                with self.assertRaises(ValueError):
                    checked_stream(f,7)

    def test_empty_or_unavailable(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d)
            self.assertFalse((root/"result").exists())
            with self.assertRaises(ValueError):
                execute([],root/"result",root,root/"weights","a"*64)
            with self.assertRaises(ValueError):
                execute([root],root/"result",root,root/"weights","a"*64)
            self.assertFalse((root/"result").exists())


if __name__=="__main__":
    unittest.main()
