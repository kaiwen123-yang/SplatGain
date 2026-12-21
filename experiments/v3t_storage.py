"""D57 private outputs only. Never delete trajectories, fitted weights, source data or final maps."""
import os,sys,subprocess
from pathlib import Path
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3q_storage import share
from experiments.v3j_protocol import keep,verify

BASE=Path(os.environ['BASE'])
COR=Path(os.environ['COR'])
DATA=BASE/'run'
PUB=BASE/'repo/results/v3t'
assert BASE.resolve()==BASE and DATA.resolve()==DATA and PUB.resolve()==PUB
assert COR.resolve()==COR and COR==Path(os.environ['VR'])/'corridor'
assert COR.parent!=BASE and BASE.parent==COR.parent.parent
assert Path.cwd().resolve()==BASE/'repo'

def receipt(relative,commit):
    # A verified GitHub tip must be supplied after readback. Every quoted output must be unchanged.
    expected=subprocess.check_output(['git','show',commit+':results/v3t/'+relative])
    path=PUB/relative
    assert expected==path.read_bytes()
    return path

def discard(files):
    if not all(p.is_file() and p.resolve()==p and p.is_relative_to(BASE) and
               p.stat().st_nlink==1 and not p.is_symlink() for p in files):
        raise RuntimeError('unexpected owner, file type or link')
    count=sum(p.stat().st_size for p in files)
    for p in files:p.unlink()
    return count

def derived(commit):
    assert not (PUB/'reclaimed.csv').exists()
    seals=read(receipt('corridor_receipts.csv',commit))
    receipt('corridor.csv',commit)
    receipt('decisions.csv',commit)
    extra=read(receipt('guard_receipts.csv',commit))
    receipt('guard_corridor.csv',commit)
    assert (BASE/'log/guardheld.exit').read_text().strip()=='0'
    assert (BASE/'log/replay.exit').read_text().strip()=='0'
    targets=[];dirs=[]
    for n in (1,2,3):
        root=BASE/f'boards/{n}'
        folder=root/'input/ledger'
        dirs.append(folder)
        assert (BASE/f'log/board{n}.exit').read_text().strip()=='0'
        info=verify(COR/f'paths/{n}')[0]
        allowed=keep(n)[1::3]
        assert len(allowed)==info['anchors']
        assert (root/'input/pack').samefile(COR/f'maps/{n}/pack')
        for j in range(len(allowed)):assert (root/'input/pack'/f'{j}.npz').is_file()
        expected=[folder/f'{i}.npz' for i in allowed]
        for k in ('ledger.csv','sealed.json'):
            assert digest(folder/k)==digest(COR/f'maps/{n}/ledger'/k)
            expected.append(folder/k)
        assert set(folder.iterdir())==set(expected)
        targets.extend(expected)
        for name in ('selective','pool','noedge','force','frequency'):
            for tag in ('','limit_'):
                key=tag+name
                row,=[v for v in seals if v['arm']==key and v['fold']==str(n)]
                assert digest(root/key/'field.npz')==row['model']
                assert row['track']==info['poses'] and row['inputs']==info['inputs']
        for a in ('guarded','guardpool','limit_guarded','limit_guardpool'):
            z,=[x for x in extra if x['arm']==a and x['fold']==str(n)]
            assert digest(BASE/f'guard_boards/{n}/{a}/field.npz')==z['model']
            assert z['inputs']==info['inputs'] and z['track']==info['poses']
    assert len(targets)==2322
    free=discard(targets)
    for p in dirs:p.rmdir()
    print('ledger and duplicate indices',free)
    publish(PUB,'reclaimed',[dict(kind='reconstructed_ledger',files=len(targets),logical_bytes=free,verified=commit)])

def compact(family):
    rows=[]
    def coalesce(group,paths):
        assert all(p.is_relative_to(BASE) and p.resolve()==p and p.stat().st_nlink==1 for p in paths)
        sums=[digest(p) for p in paths]
        for p,b,sha in zip(paths,share(paths),sums,strict=True):
            assert digest(p)==sha
            rows.append(dict(scope=group,group=p.parent.name,bytes=p.stat().st_size,shared_ranges=b,file_sha=sha))
    if family=='corridor':
        for n in (1,2,3):
            for tag in ('','limit_'):
                group=[BASE/f'boards/{n}/{tag}{a}/field.npz' for a in ('selective','pool','noedge','force','frequency')]
                group.extend(BASE/f'guard_boards/{n}/{tag}{a}/field.npz' for a in ('guarded','guardpool'))
                coalesce(str(n),group)
    elif family=='spacing':
        meta=read(PUB/'gap_details.csv')
        assert len(meta)==42
        for s in sorted(set(r['scene'] for r in meta)):
            group=[DATA/f"maps/{s}/{r['arm']}_{r['seed']}/map.npz" for r in meta if r['scene']==s]
            assert len(group)==6
            coalesce(s,group)
    elif family=='tum':
        meta=read(PUB/'seals.csv')
        assert len(meta)==196
        extra=read(PUB/'guard_details.csv')
        assert len(extra)==42
        meta+=extra
        for s in sorted(set(r['scene'] for r in meta)):
            group=[DATA/f"maps/{s}/{r['arm']}_{r['seed']}/map.npz" for r in meta if r['scene']==s]
            assert len(group)==34
            coalesce(s,group)
    else:raise ValueError(family)
    publish(PUB,'storage_'+family,rows)
    print('verified extents',sum(r['shared_ranges'] for r in rows))

def previews(commit):
    assert not (PUB/'temporary.csv').exists()
    receipt('comparison.mp4',commit)
    receipt('comparison.png',commit)
    tmp=BASE/'tmp'
    files=[tmp/f'head_{i}.png' for i in range(7)]+[tmp/'board.png']
    first=tmp/'first_edges.csv'
    if first.exists():
        old=read(first)
        new=read(receipt('edge_summary.csv',commit))
        assert len(old)==len(new)==44
        for a,b in zip(old,new,strict=True):
            assert all(a[k]==b[k] for k in a if a['region']=='interior' or k!='harm_delta_pp')
        files.append(first)
    count=discard(files)
    publish(PUB,'temporary',[dict(kind='checked_previews',files=len(files),logical_bytes=count,verified=commit)])
    print('temporary',count)
if __name__=='__main__':
    if sys.argv[1]=='ledger':derived(sys.argv[2])
    elif sys.argv[1]=='previews':previews(sys.argv[2])
    else:compact(sys.argv[1])
