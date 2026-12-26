"""Publish only schema-checked aggregate scores of public RGB-D event windows."""
from pathlib import Path
import gzip
from hashlib import sha256
import io
import csv
import math
import sys
from experiments.v3z_protocol import PUB,OUT,DEV,TRAIN,CASES,read

FIELDS = {"scene","event","case","arm","view","field","old_size","patch","trans_cm","rot_deg",
          "moved","old_tiles","new_tiles","old_mass","new_mass","added","valid","hit","ok2","ok5",
          "ok10","edge","edge_ok","near","far","abs_m","cap_m","sse","channels","restored","damaged"}


def publish_factorial():
    from experiments.v3z_factorial import ARMS
    dest = PUB/"events"
    dest.mkdir(parents=True,exist_ok=True)
    for s in DEV:
        p = OUT/"factorial"/s/"records.csv"
        meta, = [x for x in read(PUB/"factorial_receipts.csv") if x["scene"]==s]
        blob = p.read_bytes()
        assert sha256(blob).hexdigest()==meta["scores"]
        rows = list(csv.DictReader(io.StringIO(blob.decode("ascii"))))
        assert len(rows)==int(meta["rows"])==2808
        for r in rows:
            assert set(r)==FIELDS and r["scene"]==s
            assert r["case"] in CASES and r["arm"] in ARMS and r["view"] in ("fixed","follow")
            assert len(r["field"])==64 and int(r["field"],16)>=0
            assert all(math.isfinite(float(r[k])) for k in FIELDS-{"scene","field","case","arm","view"})
        f = dest/(s+".csv.gz")
        f.write_bytes(gzip.compress(blob,mtime=0))
        assert gzip.decompress(f.read_bytes())==blob
        print(s,len(rows),len(blob),f.stat().st_size,flush=True)


if __name__=="__main__":
    publish_factorial()
