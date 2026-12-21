"""Audit sealed outputs, public-only totals and the pre-declared main gate before delivery."""
import os,subprocess,json,hashlib,gzip,csv
from pathlib import Path
from PIL import Image
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish

ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'results/v3t'
BASE=Path(os.environ['BASE'])
def verdict(mac,edge,tests):
    def ref(group,version,metric='ok10_pct'):
        return float(next(r[metric] for r in mac if r['split']==group and r['arm']==version))
    check=[r for r in tests if r['split']=='dev' and r['arm']=='selective' and r['control'] in ('ddd','pool') and r['metric']=='ok10_pct']
    assert len(check)==2
    result={r['control']:int(r['stable']) for r in check}
    gap=ref('dev','selective','edge10_pct')-ref('dev','snet','edge10_pct')
    t,=[r for r in edge if r['split']=='dev' and r['control']=='snet' and r['region']=='interior']
    dh=float(t['harm_delta_pp'])
    return dict(stable_against_direct=result['ddd'],stable_against_mlp=result['pool'],
                edge_change_pp=gap,interior_harm_change_pp=dh,dual=int(all(result.values())),
                retained_edge=int(gap>=0),reduced_interior_harm=int(dh<0),
                all_criteria=int(gap>=0 and dh<0 and all(result.values())))
def verify():
    def rows(name):return read(PUB/f'{name}.csv')
    sizes=dict(models=18,references=56,diagnostic=2688,matched=336,assignment=32,
               gate_cases=336,loop_errors=536,local_replay=12,forks=5504,
               guard_details=42,guard_receipts=39,guard_decisions=6,guard_corridor=52,guard_macro=4,extended=128,seals=196,cost=196,tum=322,corridor=88,corridor_receipts=66,
               decisions=18,edge_scenes=462,edge_summary=44,distance_scenes=336,distance=32)
    for k,v in sizes.items():
        n=len(rows(k))
        assert n==v,(k,n,v)
    strata={(s,c,b) for s in ('dev','training') for c in ('snet','ddd','pool','force')
            for b in ('edge','within4','four_to_sixteen','beyond16')}
    assert strata=={(r['split'],r['control'],r['band']) for r in rows('distance')}
    stats=verdict(rows('macro'),rows('edge_summary'),rows('paired'))
    publish(PUB,'verdict',[stats])
    print(stats)
    paths=read(PUB/'curves/index.csv')
    assert len(paths)==18
    for r in paths:
        raw=(PUB/'curves'/r['asset']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['packed']
        assert hashlib.sha256(gzip.decompress(raw)).hexdigest()==r['trace']
    for r in rows('models'):
        p=BASE/f"run/fit/{r['arm']}_{r['seed']}"
        assert digest(p/'model.pt')==r['model'] and digest(p/'steps.csv')==r['trace']
    for r in rows('seals'):
        p=BASE/f"run/maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert digest(p/'events.csv')==r['events'] and digest(p/'edit.npz')==r['edits']
        assert json.loads((p/'done.json').read_text())['output_sha']==r['field']
    for r in rows('corridor_receipts'):
        f=BASE/'boards'/r['fold']/r['arm']/'field.npz'
        if f.exists():assert digest(f)==r['model']
    summary=[]
    def append(kind,n,distinct,times,valid):
        summary.append(dict(kind=kind,new_fields=n,unique_new=distinct,readouts=times,scorable_queries=valid))
    assert sum(int(v['views']) for v in rows('tum'))==287*46
    append('tum',196,len({r['field'] for r in rows('seals')}),287*46,287)
    for k in ('1','2','3'):
        records=[r for r in rows('corridor_receipts') if r['fold']==k]
        n=int(records[0]['views'])
        unique={r['model'] for r in records if (BASE/'boards'/k/r['arm']/'field.npz').exists()}
        assert len(records)==22 and len(set(r['cameras'] for r in records))==1
        assert len(set(r['inputs'] for r in records))==1
        append('corridor_'+k,10,len(unique),22*n,n)
    for t in rows('guard_details'):
        src=BASE/f"run/maps/{t['scene']}/{t['arm']}_{t['seed']}"
        assert json.loads((src/'done.json').read_text())['output_sha']==t['image']
    append('tum_extra',42,len({r['image'] for r in rows('guard_details')}),287*6,287)
    for k in ('1','2','3'):
        v=[t for t in rows('guard_receipts') if t['fold']==k]
        assert len(v)==13 and len({x['cameras'] for x in v})==1
        new=[r for r in v if 'guard' in r['arm']]
        assert len(new)==4
        for t in new:
            assert digest(BASE/f"guard_boards/{k}/{t['arm']}/field.npz")==t['model']
        append('held_extra_'+k,4,len({t['model'] for t in new}),4*int(v[0]['views']),int(v[0]['views']))
    gap=rows('gap_details')
    assert len(gap)==42 and len(rows('gap_macro'))==4
    for r in gap:
        f=BASE/f"run/maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert json.loads((f/'done.json').read_text())['output_sha']==r['image']
    append('spacing_extra',42,len({t['image'] for t in gap}),287*6,287)
    assert sum(t['new_fields'] for t in summary)==322 and sum(t['readouts'] for t in summary)==46754
    publish(PUB,'receipt',summary)
    table=PUB/'comparison.png'
    with Image.open(table) as im:
        assert im.width==2512 and im.height>3000
        im.verify()
    film=PUB/'comparison.mp4'
    v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',str(film)]))['streams'][0]
    assert int(v['nb_frames'])==2301 and v['width']==1600 and v['height']==944 and float(v['duration'])==191.75
    assert v['r_frame_rate']=='12/1' and v['codec_name']=='h264'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(film),'-f','null','-'],check=True)
    publish(PUB,'media',[dict(file=f.name,size=f.stat().st_size,sha256=digest(f)) for f in (table,film)])
    print(summary)
if __name__=='__main__':verify()
