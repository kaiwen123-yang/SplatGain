import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from experiments import v8_overview as status


class ReadOnlyStatus(unittest.TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)
        for n in ("receipts","log","parts"):
            (self.root/n).mkdir()
        self.log=self.root/"log/example.log"
        self.log.write_bytes(b"done")
        self.field=self.root/"parts/map.bin"
        self.field.write_bytes(b"actual")
        self.seal=self.root/"parts/sealed.json"
        self.seal.write_text(json.dumps([dict(arm="map",field=status.digest(self.field),size=6)]))
        self.row=dict(start=12,end=14,commit="0"*40,exit=0,log=self.log.name,log_sha=status.digest(self.log),
                      inputs=dict(upstream={},command=["py","-B","-m","experiments.v8_synthetic"],source="test"),
                      outputs={"parts/map.bin":status.digest(self.field),"parts/sealed.json":status.digest(self.seal)})
        self.task=self.root/"receipts/first_item.json"
        self.record()
        (self.root/"receipts/first.exit").write_text("0")

    def record(self):
        self.task.write_text(json.dumps(self.row))
        (self.root/"receipts/first.json").write_text(json.dumps(
            dict(done={"item":status.digest(self.task)},failed={})))

    def test_activity_and_full_check(self):
        with patch.object(status,"module_hash",return_value="test"):
            rows=status.overview(self.root,True,{"second"})
        self.assertEqual([r["state"]for r in rows],["verified","active"])
        self.assertEqual(rows[0]["sealed"],1)
        self.assertEqual(rows[0]["outputs"],2)
        self.assertEqual(rows[1]["children"],0)

    def test_equal_size_corruption_requires_full(self):
        self.field.write_bytes(b"edited")
        self.assertEqual(status.overview(self.root,False,set())[0]["state"],"verified")
        with patch.object(status,"module_hash",return_value="test"),self.assertRaises(AssertionError):
            status.overview(self.root,True,set())

    def test_log_child_and_dependency_are_verified(self):
        self.task.write_text("{}")
        with self.assertRaises(AssertionError):
            status.overview(self.root,False,set())
        self.row["inputs"]["upstream"]={"item":"invalid"}
        self.record()
        with self.assertRaises(AssertionError):
            status.overview(self.root,False,set())
        self.row["inputs"]["upstream"]={}
        self.record()
        self.log.write_bytes(b"changed")
        with self.assertRaises(AssertionError):
            status.overview(self.root,False,set())

    def test_refuse_unrelated_file(self):
        with self.assertRaises(ValueError):
            status.within(self.root/"parts","../log/example.log")


if __name__=="__main__":
    unittest.main()
