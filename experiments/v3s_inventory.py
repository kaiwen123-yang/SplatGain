"""Inventory the pinned public project. Blob hash coverage is distinct from scientific review."""
from collections import Counter
import csv,hashlib,subprocess,json,ast,sys
from pathlib import Path
from experiments.v3h_stream_report import publish
ROOT=Path('results/v3s')
MAIN='28ff3806a1016843a145e14e6407f484daf3d047'
REFS=[MAIN,'04ba2e70d33f2362a9ae92254dc9ad7fc221c665','faa359fe39bd18170eb4bbf58cbf2f0210e178cb','2c656b371581ef3c067ace899c3e1c04b0809836']
def git(*args):return subprocess.check_output(['git',*args])
def scan():
    refs=git('rev-list','--objects',*REFS).splitlines()
    files=git('ls-tree','-r','-z',MAIN).split(b'\0')[:-1]
    tree={line.split(b'\t',1)[1].decode():line.split(b'\t')[0].split()[-1] for line in files}
    names={}
    for name,oid in tree.items():names.setdefault(oid,[]).append(name)
    index=[];counts=Counter();volume=Counter();seen=set();tests=[]
    proc=subprocess.Popen(['git','cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for item in refs:
        token=item.split()[0]
        if token in seen:continue
        seen.add(token)
        proc.stdin.write(token+b'\n')
        proc.stdin.flush()
        key,kind,n=proc.stdout.readline().split()
        b=proc.stdout.read(int(n))
        assert proc.stdout.read(1)==b'\n' and key==token
        assert hashlib.sha1(kind+b' '+n+b'\0'+b).hexdigest().encode()==key
        counts[kind]+=1
        volume[kind]+=len(b)
        for name in names.get(key,()):
            title='';cases=0;lines=0
            if b'\0' not in b:
                lines=len(b.splitlines())
                if name.endswith('.md'):
                    title=next((x.strip('# ')[:130] for x in b.decode('utf-8-sig').splitlines() if x.startswith('# ')),'')
                if name.startswith('tests/') and name.endswith('.py'):
                    t=ast.parse(b)
                    cases=sum(isinstance(v,(ast.FunctionDef,ast.AsyncFunctionDef)) and v.name.startswith('test') for v in ast.walk(t))
                    tests.append(dict(file=name,cases=cases))
            index.append(dict(file=name,git_blob=key.decode(),bytes=len(b),lines=lines,test_definitions=cases,heading=title))
    proc.stdin.close()
    assert proc.wait()==0 and len(index)==len(tree)
    publish(ROOT,'inventory',sorted(index,key=lambda x:x['file']))
    publish(ROOT,'objects',[dict(kind=k.decode(),objects=counts[k],bytes=volume[k]) for k in sorted(counts)])
    print(len(tree),sum(x['bytes'] for x in index),len(seen),sum(volume.values()),counts)
    print(len(tests),sum(x['cases'] for x in tests),sum(x['lines'] for x in index),flush=True)

def films():
    rows=[]
    for stage in 'lmnopqr':
        path=f'results/v3{stage}/comparison.mp4'
        key=git('rev-parse',MAIN+':'+path).decode().strip()
        # Stream the committed object directly. No checkout of large media.
        proc=subprocess.Popen(['git','cat-file','blob',key],stdout=subprocess.PIPE)
        p=subprocess.run(['ffmpeg','-loglevel','error','-xerror','-threads','2','-i','pipe:0','-map','0:v:0','-vsync','0','-f','null','-','-progress','pipe:1'],
                         stdin=proc.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        proc.stdout.close()
        if proc.wait() or p.returncode:
            # Non-streamable MOV containers require the existing sealed source path.
            real=Path(git('rev-parse','--git-common-dir').decode().strip()).resolve().parent/path
            assert git('hash-object',str(real)).decode().strip()==key
            result=subprocess.check_output(['ffmpeg','-loglevel','error','-xerror','-threads','2','-i',str(real),'-map','0:v:0','-vsync','0','-f','null','-','-progress','pipe:1'])
        else:result=p.stdout
        info=dict(x.split('=',1) for x in result.decode().splitlines() if '=' in x)
        assert info['progress']=='end'
        rows.append(dict(file=path,blob=key,frames=int(info['frame']),end_us=int(info['out_time_us'])))
        print(rows[-1],flush=True)
    publish(ROOT,'films',rows)

if __name__=='__main__':
    scan()
    films()
