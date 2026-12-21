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
PUB=BASE/'repo/results/v3u'
assert BASE.resolve()==BASE and DATA.resolve()==DATA and PUB.resolve()==PUB
assert COR.resolve()==COR and COR==Path(os.environ['VR'])/'corridor'
assert COR.parent!=BASE and BASE.parent==COR.parent.parent
assert Path.cwd().resolve()==BASE/'repo'

def receipt(relative,commit):
    # A verified GitHub tip must be supplied after readback. Every quoted output must be unchanged.
    expected=subprocess.check_output(['git','show',commit+':results/v3u/'+relative])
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
    receipt('revisit.csv',commit)
    receipt('map_bytes.csv',commit)
    assert (BASE/'log/revisit.exit').read_text().strip()=='0'
    assert (BASE/'log/views.exit').read_text().strip()=='0'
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
        for name in ('joint','pool','isolated','blind','no_undo','single','noregret'):
            for tag in ('','limit_'):
                key=tag+name
                row,=[v for v in seals if v['arm']==key and v['fold']==str(n)]
                assert digest(root/key/'field.npz')==row['model']
                assert row['track']==info['poses'] and row['inputs']==info['inputs']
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
            rows.append(dict(scope=group,group=str(p.parent.relative_to(BASE)),bytes=p.stat().st_size,shared_ranges=b,file_sha=sha))
    if family=='corridor':
        for n in (1,2,3):
            for tag in ('','limit_'):
                group=[BASE/f'boards/{n}/{tag}{a}/field.npz' for a in ('joint','pool','isolated','blind','no_undo','single','noregret')]
                coalesce(str(n),group)
    elif family=='tum':
        meta=read(PUB/'seals.csv')
        assert len(meta)==224
        for scene in sorted(set(r['scene'] for r in meta)):
            paths=[DATA/f"maps/{scene}/{r['arm']}_{r['seed']}/map.npz" for r in meta if r['scene']==scene]
            assert len(paths)==32
            for name in ('cold','contrast'):
                more=read(PUB/f'{name}_tum.csv')
                assert len(more)==42
                paths.extend(BASE/f"{name}/maps/{scene}/{r['arm']}_{r['seed']}/map.npz" for r in more if r['scene']==scene)
            assert len(paths)==44
            for r in read(PUB/'repeat_tum.csv'):
                if r['scene']!=scene or r['arm'] not in ('base_m','shuffle_m','shuffle_t'):continue
                root='reshuffle' if r['arm']=='shuffle_t' else 'matchpool'
                paths.append(BASE/root/'maps'/scene/('noregret_'+r['order'])/'map.npz')
            assert len(paths)==53
            coalesce(scene,paths)
    else:raise ValueError(family)
    publish(PUB,'storage_'+family,rows)
    print('verified extents',sum(r['shared_ranges'] for r in rows))

def obsolete(commit):
    # Only the isolated early-label batch created by the original run, never a training input.
    import torch
    from experiments.v3u_forks import BANK,signature
    from experiments.v3u_retime import OLD,prior
    assert OLD==BASE/'run/work' and OLD.resolve()==OLD and not (PUB/'obsolete.csv').exists()
    meta=read(receipt('clock_check.csv',commit))
    assert len(meta)==344 and sum(int(x['full_check']) for x in meta)==10
    assert len(read(receipt('branches.csv',commit)))==12800
    assert (BASE/'log/causal.exit').read_text().strip()=='0'
    assert (BASE/'log/forks.exit').read_text().strip()=='0'
    assert OLD!=BANK and BANK.resolve()==BANK and BANK==DATA/'causal'
    first,second=prior(),signature()
    assert first!=second
    files=[]
    for r in meta:
        rel=r['scene']+'/'+r['index']+'.pt'
        a,b=OLD/rel,BANK/rel
        earlier,corrected=(torch.load(p,weights_only=True,map_location='cpu') for p in (a,b))
        assert earlier['sig']==first and corrected['sig']==second and earlier['prefix']==corrected['prefix']
        assert torch.equal(earlier['labels'][:,:,1],corrected['labels'][:,:,1])
        assert all(torch.equal(earlier['inputs'][k],t) for k,t in corrected['inputs'].items())
        assert all(torch.equal(earlier[k],corrected[k]) for k in ('trace','keep','plan','audit'))
        files.append(a)
    assert set(OLD.glob('*/*.pt'))==set(files)
    size=discard(files)
    publish(PUB,'obsolete',[dict(kind='quarantined_fifth_step',files=len(files),logical_bytes=size,verified=commit)])
    print('obsolete',len(files),size)

if __name__=='__main__':
    if sys.argv[1]=='ledger':derived(sys.argv[2])
    elif sys.argv[1]=='obsolete':obsolete(sys.argv[2])
    else:compact(sys.argv[1])
