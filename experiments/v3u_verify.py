"""Recompute the predeclared pass conditions, cross-check candidates, readouts and all media."""
import os,json,subprocess,hashlib,gzip
from statistics import mean
from pathlib import Path
from PIL import Image
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3u_thresholds import run as thresholds
from experiments.v3u_forks import PUB,DATA
B=DATA.parent

def audit():
    thresholds()
    def rows(k):return read(PUB/(k+'.csv'))
    sizes=dict(recovery=8,recovery_cases=24,block_effects=21,trajectory_effects=210,matched_horizon=24,contrast_models=6,contrast_tum=42,contrast_macro=4,within_train=24,cold_tum=42,cold_models=6,cold_macro=4,analytic=7,panel_check=28,anchors=7,references=98,revisit=36,branches=12800,edits=2752,diagnostic=12096,models=18,
        permutation=1512,timing=1344,allocation=144,foregone=16,combinations=16,film_frames=287,film_focus=5,
        tum=329,seals=224,cost=224,corridor=100,corridor_receipts=75,decisions=24,
        distance=64,distance_scenes=672,pair_scenes=714,region_scenes=756,pair_summary=68,region_summary=72,map_bytes=15)
    for name,count in sizes.items():
        n=len(rows(name));assert n==count,(name,n,count)
    if (PUB/'clock_check.csv').exists():
        assert len(rows('clock_check'))==344 and sum(int(r['full_check']) for r in rows('clock_check'))==10
    assert len([r for r in rows('endogenous') if r['h']=='7'])==168
    for r in rows('models'):
        p=DATA/f"fit/{r['arm']}_{r['seed']}"
        assert (int(r['steps']),int(r['primary_steps']),int(r['parameters']))==(864,288,43572245)
        assert digest(p/'model.pt')==r['model'] and digest(p/'steps.csv')==r['trace']
        assert digest(p/'calibration.npz')==r['folds']
        compressed=(PUB/'curves'/f"{r['arm']}_{r['seed']}.csv.gz").read_bytes()
        assert hashlib.sha256(gzip.decompress(compressed)).hexdigest()==r['trace']
    for r in rows('seals'):
        p=DATA/f"maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert digest(p/'events.csv')==r['events'] and digest(p/'edit.npz')==r['edits']
        assert json.loads((p/'done.json').read_text())['output_sha']==r['field']
        assert p.joinpath('map.npz').is_file()
    ref={v['arm']:v for v in rows('macro') if v['split']=='dev'}
    truth,=rows('verdict')
    def diff(f,t):return float(ref['joint'][f])-float(ref[t][f])
    for k,m,t in [('edge_vs_s','edge10_pct','snet'),('corrections_vs_t','fix_pp','tnet'),('corrections_vs_s','fix_pp','snet')]:
        assert abs(diff(m,t)-float(truth[k]))<1.e-8
    harms={r['arm']:float(r['harm_pct']) for r in rows('region_summary') if r['split']=='dev' and r['region']=='interior'}
    assert abs(harms['joint']-harms['snet']-float(truth['interior_harm_vs_s']))<1.e-8
    status=all((diff('edge10_pct','snet')>=0,harms['joint']<harms['snet'],diff('fix_pp','tnet')>0))
    values={(r['scene'],r['arm'],int(r['seed'])):float(r['ok10_pct']) for r in rows('tum')}
    for key,method in [('stable_direct','ddd'),('stable_mlp','pool')]:
        deltas=[]
        for s in sorted({name for name,m,k in values if name.startswith('1_')}):
            deltas.append([values[s,'joint',k]-values[s,method,k if method=='pool' else 0] for k in (11,29,47)])
        assert len(deltas)==4
        site=list(map(mean,deltas))
        stable=mean(site)>0 and sum(v>0 for v in site)>=3 and sum(mean(v)>0 for v in zip(*deltas))>=2 and min(sum(site)-v for v in site)>0
        assert int(stable)==int(truth[key])
        status=status and stable
    assert int(truth['all_criteria'])==int(status)
    for check in rows('recovery'):
        if check['seed']!='0':continue
        for arm,part in [('joint','only_joint'),(check['control'],'only_control')]:
            q=[r for r in rows('region_summary') if r['split']=='dev' and r['arm']==arm]
            assert sum(int(r['lost_s_to_t']) for r in q)==int(check['target'])
            assert sum(int(r['regained']) for r in q)==int(check['both'])+int(check[part])
    for r in rows('film_frames'):
        assert int(r['fixed'])-int(r['harmed'])==int(r['edge_net'])+int(r['interior_net'])
    for s in sorted({v['scene'] for v in rows('seals')}):
        v=[r for r in rows('film_frames') if r['scene']==s]
        def per(arm):
            return next(r for r in rows('tum') if r['scene']==s and r['seed']=='11' and r['arm']==arm)
        assert abs(100*sum(int(r['net']) for r in v)/sum(int(r['valid']) for r in v)-
                   (float(per('joint')['ok10_pct'])-float(per('tnet')['ok10_pct'])))<1.e-7
        slow=[t for t in rows('region_scenes') if t['scene']==s and t['arm']=='joint' and t['seed']=='11']
        for old,key in [('lost_s_to_t','previous'),('regained','restored')]:
            assert sum(int(k[old]) for k in slow)==sum(int(k[key]) for k in v)
    fields=len({r['field'] for r in rows('seals')})
    summary=[dict(protocol='TUM',new=224,unique_new=fields,conditions=47,queries=287,readouts=47*287)]
    for r in rows('cold_models'):
        p=B/f"cold/fit/{r['arm']}_{r['seed']}"
        assert digest(p/'model.pt')==r['model'] and digest(p/'steps.csv')==r['trace']
        recs=[v['parent'] for v in rows('cold_models') if v['seed']==r['seed']]
        assert len(recs)==2 and len(set(recs))==1
    cold=rows('cold_tum')
    for r in cold:
        p=B/f"cold/maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert json.loads((p/'done.json').read_text())['output_sha']==r['field']
    assert sum(int(v['views']) for v in cold)==6*287
    summary.append(dict(protocol='TUM_cold',new=42,unique_new=len({r['field'] for r in cold}),conditions=6,queries=287,readouts=6*287))
    contrast=rows('contrast_tum')
    for r in rows('contrast_models'):
        path=B/f"contrast/fit/{r['arm']}_{r['seed']}"
        assert digest(path/'model.pt')==r['model'] and digest(path/'steps.csv')==r['trace']
        old,=[v for v in rows('models') if v['arm']==r['arm'] and v['seed']==r['seed']]
        assert old['parent']==r['parent'] and old['parameters']==r['parameters']
    for r in contrast:
        p=B/f"contrast/maps/{r['scene']}/{r['arm']}_{r['seed']}"
        assert json.loads((p/'done.json').read_text())['output_sha']==r['field']
    assert sum(int(r['views']) for r in contrast)==287*6
    summary.append(dict(protocol='TUM_contrast',new=42,unique_new=len({r['field'] for r in contrast}),conditions=6,queries=287,readouts=6*287))
    repeat=[r for r in rows('repeat_tum') if r['arm'] in ('base_m','shuffle_m','shuffle_t')]
    assert len(repeat)==63 and sum(int(r['views']) for r in repeat)==9*287
    for r in repeat:
        path=B/('reshuffle' if r['arm']=='shuffle_t' else 'matchpool')/'maps'/r['scene']/('noregret_'+r['order'])
        assert json.loads((path/'done.json').read_text())['output_sha']==r['field']
    summary.append(dict(protocol='TUM_repeat',new=63,unique_new=len({r['field'] for r in repeat}),conditions=9,queries=287,readouts=9*287))
    for n,views in zip('123',(398,372,388)):
        runs=[r for r in rows('corridor_receipts') if r['fold']==n]
        assert len(runs)==25 and len({r['cameras'] for r in runs})==len({r['inputs'] for r in runs})==1
        unique=set()
        for r in runs:
            path=B/'boards'/n/r['arm']/'field.npz'
            if path.exists():
                assert digest(path)==r['model']
                unique.add(r['model'])
            assert int(r['views'])==views
        assert sum((B/'boards'/n/r['arm']/'field.npz').exists() for r in runs)==14
        summary.append(dict(protocol='held_'+n,new=14,unique_new=len(unique),conditions=25,queries=views,readouts=views*25))
    assert sum(r['new'] for r in summary)==413 and sum(r['readouts'] for r in summary)==48466
    publish(PUB,'receipt',summary)
    sheet=PUB/'comparison.png'
    with Image.open(sheet) as img:
        assert img.width==2512 and 5000<img.height<12000
        print('image',img.size)
        img.verify()
    movie=PUB/'comparison.mp4'
    v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',str(movie)]))['streams'][0]
    assert v['width']==1600 and v['height']==944 and v['r_frame_rate']=='12/1'
    assert int(v['nb_frames'])==2637 and float(v['duration'])==219.75
    subprocess.run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(movie),'-f','null','-'],check=True)
    publish(PUB,'media',[dict(file=p.name,size=p.stat().st_size,sha256=digest(p)) for p in (sheet,movie)])
    print(truth,summary)
if __name__=='__main__':audit()
