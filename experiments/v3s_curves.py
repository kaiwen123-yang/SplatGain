"""Publish only missed numeric step traces, comparing content against the verified v3h-p Release."""
import csv,gzip,hashlib,io,math,os,re,sys
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def produce(manifest):
    prev={x.split()[0] for x in Path(manifest).read_text().splitlines()}
    assert len(prev)==201
    public=Path('results/v3s/curves')
    public.mkdir(exist_ok=True)
    rows=[]
    specs=[('v3k-neighbour',Path(os.environ['OLD'])/'external/fit',6,864,'step,scene,sample,select,action,norm'),
           ('v3q',Path(os.environ['VQ'])/'run/fit',18,864,'step,scene,sample,edit,review,credit,reg,norm'),
           ('v3s',Path(os.environ['DATA'])/'fit',18,576,'epoch,step,loss,norm,order')]
    for tag,folder,num,steps,header in specs:
        files=sorted(t for t in folder.glob('*/steps.csv') if not t.parent.is_symlink())
        assert len(files)==num
        for f in files:
            raw=f.read_bytes()
            name=f.parent.name
            assert re.fullmatch('[a-z]+_(11|29|47)',name)
            assert sha(raw) not in prev
            prev.add(sha(raw))
            text=raw.decode('utf8')
            assert text.splitlines()[0]==header
            data=list(csv.DictReader(io.StringIO(text)))
            assert [int(r['step']) for r in data]==list(range(1,steps+1))
            for r in data:
                for k,x in r.items():
                    if k=='scene':assert x in ('2_xyz','2_desk','3_long_office_household')
                    elif k=='order':assert re.fullmatch(r'\d+-\d+-\d+-\d+',x)
                    else:assert math.isfinite(float(x))
            if tag in ('v3q','v3s'):
                arm,seed=name.split('_')
                rec,=[r for r in csv.DictReader(open(f'results/{tag}/models.csv')) if r['arm']==arm and r['seed']==seed]
                assert sha(raw)==rec['trace']
            out=public/f'{tag}-{name}.csv.gz'
            packed=gzip.compress(raw,mtime=0)
            assert gzip.decompress(packed)==raw
            out.write_bytes(packed)
            rows.append(dict(group=tag,arm=name,steps=steps,sha256=sha(raw),asset=out.name,packed=sha(packed)))
    assert len(rows)==42 and sum(r['steps'] for r in rows)==31104
    with (public/'index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(r['steps'] for r in rows))
if __name__=='__main__':produce(sys.argv[1])
