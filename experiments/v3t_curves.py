"""Only new v3t fit traces. No model, sensor or path is published."""
import csv,gzip,math,io,re
from hashlib import sha256
from experiments.v3t_forks import PUB,DATA,read,publish

def verify():
    out=PUB/'curves'
    out.mkdir(exist_ok=True)
    manifest=[]
    for r in read(PUB/'models.csv'):
        name=r['arm']+'_'+r['seed']
        assert re.fullmatch('[a-z]+_(11|29|47)',name)
        src=DATA/'fit'/name/'steps.csv'
        raw=src.read_bytes()
        rows=list(csv.DictReader(io.StringIO(raw.decode())))
        assert sha256(raw).hexdigest()==r['trace']
        assert list(rows[0])==['fold','epoch','step','objective','grad','order']
        assert len(rows)==864 and [int(v['step']) for v in rows]==list(range(1,865))
        for v in rows:
            for k,val in v.items():
                if k=='order':assert re.fullmatch(r'\d+(-\d+){5}',val)
                else:assert math.isfinite(float(val))
        payload=gzip.compress(raw,mtime=0)
        assert gzip.decompress(payload)==raw
        file=out/(name+'.csv.gz')
        file.write_bytes(payload)
        manifest.append(dict(asset=file.name,steps=len(rows),trace=r['trace'],packed=sha256(payload).hexdigest()))
    assert len(manifest)==18
    publish(out,'index',manifest)
if __name__=='__main__':verify()
