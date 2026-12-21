"""First SplatGain check. Python 3.10+ standard library only. Never starts training."""
from collections import Counter
import csv, math, sys
from pathlib import Path
from statistics import mean

def require(condition,detail):
    if not condition: raise ValueError(detail)

def source():
    parent=Path(__file__).resolve().parents[1]
    for repo in (parent,parent/'repo'):
        if (repo/'results/v3u/tum.csv').is_file():return repo/'results/v3u'
    raise FileNotFoundError('Extract the whole handover folder before running this file.')

def read(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def scene_average(rows,arm):
    relevant=[r for r in rows if r['arm']==arm and r['scene'].startswith('1_')]
    ids=('1_desk','1_desk2','1_room','1_xyz')
    seeds=('0',) if arm in ('ddd','go','fusion','analytic') else ('11','29','47')
    wanted=Counter((s,k) for s in ids for k in seeds)
    require(Counter((r['scene'],r['seed']) for r in relevant)==wanted,arm+' has missing or repeated scene/seed rows')
    return mean(mean(float(r['ok10_pct']) for r in relevant if r['scene']==s) for s in ids)

def run(root):
    rows=read(root,'tum')
    macro={r['arm']:r for r in read(root,'macro') if r['split']=='dev'}
    print('SplatGain  /  fr1  /  10 cm accuracy  /  percent')
    for arm in ('joint','ddd','pool','snet','tnet','go','noregret'):
        a=scene_average(rows,arm)
        require(math.isclose(a,float(macro[arm]['ok10_pct']),rel_tol=0,abs_tol=1e-8),'macro mismatch: '+arm)
        print(f'  {arm:10s} {a:10.6f}')
    def diff(metric):return float(macro['joint'][metric])-float(macro['tnet'][metric])
    gain=diff('fix_pp')-diff('harm_pp')
    require(abs(gain-diff('ok10_pct'))<1.e-8,'pixel partition failed')
    print(f'v3u - v3t = {diff("fix_pp"):+.6f} - ({diff("harm_pp"):+.6f}) = {gain:+.6f} pp')
    cases=[r for r in read(root,'recovery_cases') if r['control']=='ddd']
    sums={k:sum(int(t[k]) for t in cases) for k in ['both','only_joint','only_control','neither','target']}
    require(sum(sums[k] for k in ['both','only_joint','only_control','neither'])==sums['target'],'incomplete partition')
    require(sums['target']==646419 and sums['only_joint']==45114 and sums['only_control']==47865,'unexpected reference')
    print('Recovery overlap with D:',sums)
    footage=read(root,'film_frames')
    require(len(footage)==287 and len({(r['scene'],r['index']) for r in footage})==287,'wrong queries')
    for r in footage:
        require(int(r['fixed'])-int(r['harmed'])==int(r['net'])==int(r['edge_net'])+int(r['interior_net']),'bad frame '+r['index'])
    c=[r for r in read(root,'corridor') if r['arm']=='joint' and r['fold']!='0']
    require(len(c)==3 and sum(int(r['views']) for r in c)==1158 and sum(int(r['missing']) for r in c)==6,'corridor count changed')
    require(sum(int(float(r['valid'])) for r in c)==182225898,'depth denominator changed')
    v,=read(root,'verdict')
    actual=all([int(v['stable_direct']),int(v['stable_mlp']),float(v['edge_vs_s'])>=0,
                float(v['interior_harm_vs_s'])<0,float(v['corrections_vs_t'])>0])
    require(actual==bool(int(v['all_criteria'])),'inconsistent pass criteria')
    print('Archive arithmetic: PASS')
    print('Primary model meets all research criteria:', 'YES' if actual else 'NO')
    print('This checks the recorded evidence. It does not render, train, or assert deployment readiness.')
if __name__=='__main__':run(source())
