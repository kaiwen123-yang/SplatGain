"""Only release regenerable scratch data in this run. Keep all maps, pose files, UID edits and receipts."""
from pathlib import Path
import os,sys,json
import numpy as np
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3j_protocol import queries,keep,verify
from experiments.v3q_storage import share

B=Path(os.environ['BASE'])
C=Path(os.environ['COR'])
D=Path(os.environ['DATA'])
Q=Path(os.environ['VQ'])
OUT=Path(__file__).resolve().parents[1]/'results/v3r'
assert B.name=='SplatGain-v3r' and B.resolve()==B and C==B/'corridor' and D==B/'run'
assert C.resolve()==C and D.resolve()==D


def release(kind,files,*,copies=False):
    items=[]
    for p in files:
        if not p.exists():continue
        assert p.resolve()==p and p.is_relative_to(B) and p.is_file() and not p.is_symlink()
        if copies:assert p.stat().st_nlink>=2
        items.append((p,p.stat().st_size,p.stat().st_nlink,p.stat().st_ino))
    for p,size,n,ino in items:
        assert p.stat().st_ino==ino and p.stat().st_size==size
        if copies:assert p.stat().st_nlink>=2
        p.unlink()
    result=dict(stage=kind,files=len(items),released_bytes=sum(z for _,z,k,_ in items if k==1),
                alias_bytes=sum(z for _,z,k,_ in items if k>1))
    print(result,flush=True)
    return result


def references(primary=False,generated=False):
    paths=[]
    sealed=read(OUT/'references.csv')
    for n in (1,2,3):
        for a in (['joint'] if primary else (['direct','mlp'] if generated else ['go','direct','mlp'])):
            old=C/f'old/{n}/vis/{a}'
            base=Q/f'corridor/maps/{n}/vis/{a}'
            ref,=[r for r in sealed if r['scene']=='lap'+str(n) and r['arm']==a]
            assert ref['map_sha']==json.loads((old/'rendered.json').read_text())['model']
            assert ref['map_sha']==json.loads((base/'rendered.json').read_text())['model']
            assert len(read(old/'scores.csv'))==len(queries(n))
            if generated or primary:
                assert (base.parent.parent/f'maps/{a}/field.npz').exists()
                verified,=read(C/f'score/{n}/P0/{a}/X0/summary.csv')
                assert verified['model']==ref['map_sha'] and abs(float(verified['ok10_pct'])-float(ref['ok10_pct']))<1.e-6
                assert (C/f'score/{n}/P0/{a}/X0/grid.npz').exists()
            for k in queries(n):
                f=old/str(k)
                if f.exists():
                    p=base/str(k)
                    if not (generated or primary) and (not p.is_file() or (not p.samefile(f) and digest(p)!=digest(f))):continue
                    paths.append(f)
    return release('base_joint' if primary else ('render_secondary' if generated else 'base_secondary'),paths)


def exported(folds):
    files=[]
    for n in folds:
        folder=B/f'go/input/{n}'
        info=json.loads((folder/'go.json').read_text())
        assert digest(C/f'maps/{n}/GOFusion.ply')==info['sha'] and info['writes']==len(keep(n))
        assert verify(C/f'paths/{n}')[0]['poses']==info['poses']
        for sensor in ('rgb0','depth0','cam0','cam1'):
            src=B/'go/input/blobs'/('depth0' if sensor=='depth0' else 'rgb0')
            for k in keep(n):
                p=folder/f'mav0/{sensor}/data/m{k:05d}.png'
                if p.exists():
                    assert p.samefile(src/p.name)
                    files.append(p)
    return release('go_links_'+str(folds[0]),files,copies=True)


def inputs():
    records=read(OUT/'prefixes.csv')
    assert len(records)==56 and len(read(OUT/'horizons.csv'))==56*71*2
    files=[]
    for r in records:
        d=D/f"prefix/{r['scene']}"
        p=d/(r['index']+'.npz')
        assert r['role']=='diagnostic' and (d/(r['index']+'.pt')).exists() and (d/(r['index']+'.ray')).exists()
        if p.exists():
            assert p.stat().st_size==int(r['bytes'])
            files.append(p)
    return release('prefixes',files)


def coalesce():
    rows=[]
    corr=read(OUT/'fields.csv')+read(OUT/'coverage.csv')
    for n in ('1','2','3','all'):
        for limited in [False,True]:
            keepers=[r for r in corr if r['fold']==n and r['build']=='P1' and r['arm']!='go'
                    and r['readout'] in ('X1','inside') and r['arm'].startswith('limit_')==limited]
            if n=='all' and limited:continue
            assert len(keepers)==(6 if limited or n=='all' else 18)
            root=C/('limit' if limited else 'maps')/n/'maps'
            paths=[root/r['arm']/'field.npz' for r in keepers]
            for p,r in zip(paths,keepers,strict=True):
                assert p.resolve()==p and p.stat().st_nlink==1 and digest(p)==r['model']
            for p,r,b in zip(paths,keepers,share(paths),strict=True):
                assert digest(p)==r['model']
                rows.append(dict(family='corridor',scene=n,arm=r['arm'],size=p.stat().st_size,shared=b,hash=r['model']))
            print('fields',n,limited,len(keepers),flush=True)
    receipts=read(OUT/'seals.csv')
    for s in sorted(set(r['scene'] for r in receipts)):
        group=[r for r in receipts if r['scene']==s]
        paths=[D/f"maps/{s}/{r['arm']}_{r['seed']}/map.npz" for r in group]
        assert len(paths)==43 and all(p.resolve()==p and p.stat().st_nlink==1 for p in paths)
        hashes=list(map(digest,paths))
        for p,sha,t in zip(paths,hashes,share(paths),strict=True):
            assert digest(p)==sha
            rows.append(dict(family='TUM',scene=s,arm=p.parent.name,size=p.stat().st_size,shared=t,hash=sha))
        print('TUM',s,len(paths),flush=True)
    publish(OUT,'storage',rows)


def reviewers():
    assert len(read(OUT/'receipt.csv'))==14 and len(read(OUT/'storage.csv'))==379
    records=read(OUT/'review_budget.csv')
    result=[]
    for n in ('1','2','3'):
        d=C/f'maps/{n}/maps'
        group=[r for r in records if r['fold']==n]
        assert [r['arm'] for r in group]==['native','reviewd','reviewm']
        paths=[d/arm/'field.npz' for arm in ('ttt','reviewd','reviewm')]
        for p,r in zip(paths,group,strict=True):
            assert p.resolve()==p and p.stat().st_nlink==1 and digest(p)==r['map_sha']
        for p,r,m in zip(paths,group,share(paths),strict=True):
            assert digest(p)==r['map_sha']
            if r['arm']!='native':
                result.append(dict(fold=n,arm=r['arm'],size=p.stat().st_size,shared=m,hash=r['map_sha']))
    publish(OUT,'review_storage',result)
    print('shared reviewer bytes',sum(r['shared'] for r in result))


def ledger():
    # Retain compact map packets used by the next solver. Ledger NPZ files fed only association.
    assert len(read(OUT/'inventory.csv'))==78
    files=[]
    for n in [1,2,3,'all']:
        d=C/f'maps/{n}'
        seal=verify(C/f'paths/{n}')[0]
        q=json.loads((d/'ledger/sealed.json').read_text())
        r=json.loads((d/'pack/sealed.json').read_text())
        assert q['trajectory']==r['track']==seal['poses'] and q['points']==r['points']
        assert len(read(d/'decisions.csv'))==(6 if n=='all' else 18)
        assert (d/'selection.npz').exists() and (d/'pairs.npz').exists()
        assert all((d/f'pack/{j}.npz').is_file() for j in range(seal['anchors']))
        assert all((d/f"maps/{v['arm']}/field.npz").is_file() for v in read(d/'decisions.csv'))
        if n!='all':assert len(read(d/'reviews.csv'))==3
        assert len(read(d/'ledger/ledger.csv'))==seal['anchors']
        files.extend(d/f'ledger/{i}.npz' for i in keep(n)[1::3])
    return release('ledger_only',files)


def finish():
    assert len(read(OUT/'coverage.csv'))==7 and len(read(OUT/'decisions.csv'))==60
    assert len(read(OUT/'storage.csv'))==379
    out=[references(True),inputs()]
    if not (OUT/'release_ledger.csv').exists():out.append(ledger())
    if not (OUT/'release_continuous.csv').exists():out.append(exported(['all']))
    out.append(release('media_previews',list(C.glob('preview_*.jpg'))))
    return out


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='share':coalesce()
    elif mode=='review':reviewers()
    else:
        name='release_'+mode
        assert not (OUT/(name+'.csv')).exists()
        if mode=='base':rows=[references()]
        elif mode=='render':rows=[references(generated=True)]
        elif mode=='ledger':rows=[ledger()]
        elif mode=='continuous':rows=[exported(['all'])]
        elif mode=='go':rows=[exported([1,2,3])]
        elif mode=='final':rows=finish()
        else:raise ValueError(mode)
        publish(OUT,name,rows)
