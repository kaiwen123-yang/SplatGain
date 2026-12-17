"""Validate tracking, coverage, depth and resource records from independent trials."""
from pathlib import Path
from argparse import ArgumentParser
from statistics import mean
import math
import numpy as np
from experiments.v3b_report import read,save
from experiments.v3c_series import PLAN
from experiments.v3d_run import ORDER

BASE=Path(__file__).resolve().parents[1]/'results/v3d'
METRICS=('issued_ate_cm','issued_rpe_mm','issued_rpe_deg','final_ate_cm','final_rpe_mm',
         'final_rpe_deg','coverage_pct','issued_first_cm','issued_first_deg','issued_available_cm',
         'hit_l1_cm','common_cm','l1_miss1m_cm','ok2_pct','ok5_pct','ok10_pct','edge2_pct',
         'near_pct','far_pct','miss_pct','psnr_db','ssim','lpips_squeeze','raw_cm','moment_cm',
         'elapsed_s','adapter_s','without_adapter_s','valid_fps','fps','gpu_mib','rss_mib','cpu_s',
         'points','map_mib','rgb_ms','rgb_p95_ms')
LARGER={'valid_fps','fps','coverage_pct','ok2_pct','ok5_pct','ok10_pct','edge2_pct','psnr_db','ssim'}


def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-9):
        raise ValueError('inconsistent ledger '+str((a,b)))


def check(folder,scene):
    rows=read(folder/'systems.csv')
    n=PLAN[scene][0]
    sensor=[i for i in range(n) if i%40!=39]
    queries=list(range(39,n,40))
    if [r['arm'] for r in rows]!=['sg','stereo']:
        raise ValueError('missing system')
    for key in ('device','cores','manifest','attempts','scheduled','origin','common','rays','scored','common_pixels'):
        if rows[0][key]!=rows[1][key]:
            raise ValueError('unpaired '+key)
    views=read(folder/'views.csv')
    times=read(folder/'render.csv')
    usage=read(folder/'memory.csv')
    clocks=read(folder/'clocks.csv')
    pair=read(folder/'paired.csv')
    contract=read(folder/'contract.csv')
    if [r['arm'] for r in contract]!=['sg','stereo'] or len({r['input_sha'] for r in contract})!=1:
        raise ValueError('missing raw sensor contract')
    if (int(contract[1]['regenerated_right'])!=len(sensor) or
            contract[0]['issued_sha']==contract[1]['issued_sha'] or
            contract[0]['final_sha']==contract[1]['final_sha']):
        raise ValueError('bad right view or identical trajectory source')
    support=[]
    for r in rows:
        arm=r['arm']
        rec,=[q for q in contract if q['arm']==arm]
        if (r['manifest']!=rec['manifest'] or rec['map_sha']!=r['sha'] or r['integrated']!=rec['integrated']
                or r['scheduled']!=rec['map_slots'] or r['attempts']!=rec['offered']):
            raise ValueError('unpaired input')
        if (r['scene']!=scene or int(r['attempts'])!=len(sensor) or int(r['scheduled'])!=len(range(0,n,8))
                or int(r['integrated'])>int(r['scheduled']) or int(r['cores'])!=8 or int(r['clients'])!=1
                or r['device']!='NVIDIA RTX PRO 6000 Blackwell Server Edition'):
            raise ValueError('changed device or input')
        if arm=='stereo' and r['binary']!='2d54f28e0201c179b2b6ed3744ff9f92b14649d3c9c3bce6bcb10bec7ded199a':
            raise ValueError('unrecognized GOFusion')
        t=[v for v in times if v['arm']==arm]
        if len(t)!=PLAN[scene][3] or len({v['index'] for v in t})!=len(t):
            raise ValueError('incorrect render count')
        close(np.median([float(v['host_rgb_ms']) for v in t]),r['rgb_ms'])
        samples=[v for v in usage if v['arm']==arm]
        if len(samples)!=int(r['samples']) or max(int(v['gpu_clients']) for v in samples)!=1:
            raise ValueError('resource records')
        close(max(int(v['device_bytes']) for v in samples)/2**20-float(r['idle_mib']),r['gpu_mib'])
        cl=[v for v in clocks if v['arm']==arm]
        if [int(v['index']) for v in cl]!=sensor or sum(int(v['issued']) for v in cl)!=int(r['poses']):
            raise ValueError('camera count')
        if sum(int(v['common']) for v in cl)!=int(r['common']):
            raise ValueError('wrong shared clock')
        close(int(r['poses'])/len(cl)*100,r['coverage_pct'])
        close(int(r['attempts'])/float(r['elapsed_s']),r['fps'])
        r['valid_fps']=int(r['poses'])/float(r['elapsed_s'])
        r['adapter_s']=float(r['prep_s']) if arm=='stereo' else 0.
        r['without_adapter_s']=float(r['elapsed_s'])-r['adapter_s']
        for mode,key in [('depth','hit_l1_cm'),('raw','raw_cm'),('moment','moment_cm')]:
            part=[v for v in views if v['arm']==arm and v['mode']==mode]
            if [int(v['index']) for v in part]!=queries:
                raise ValueError('missing query')
            scored=[v for v in part if v['status']=='ok']
            if len(scored)!=PLAN[scene][4]:
                raise ValueError('changed evaluation set')
            support.append([(v['index'],v['valid']) for v in scored])
            hits=sum(int(v['hit']) for v in scored)
            close(100*sum(float(v['l1_sum_m']) for v in scored)/hits,r[key])
            if mode=='depth':
                valid=sum(int(v['valid']) for v in scored)
                for col in ('ok2','ok5','ok10','near','far','miss'):
                    close(100*sum(int(v[col]) for v in scored)/valid,r[col+'_pct'])
        if [v['index'] for v in pair]!=[x[0] for x in support[-1]]:
            raise ValueError('common query mismatch')
        hits=sum(int(v['common']) for v in pair)
        if hits!=int(r['common_pixels']):
            raise ValueError('common hits mismatch')
        if hits:
            close(100*sum(float(v['sg_m' if arm=='sg' else 'go_m']) for v in pair)/hits,r['common_cm'])
        for k in METRICS:
            if r[k]!='' and not math.isfinite(float(r[k])):
                raise ValueError('invalid '+k)
    if any(s!=support[0] for s in support):
        raise ValueError('reference mask changed')
    common=[v['index'] for v in clocks if v['arm']=='sg' and v['common']=='1']
    if common!=[v['index'] for v in clocks if v['arm']=='stereo' and v['common']=='1']:
        raise ValueError('different clock support')
    return rows


def aggregate(pairs):
    for key in METRICS:
        eligible=[r for r in pairs if r[0][key]!='' and r[1][key]!='']
        if not eligible:
            continue
        values=[[float(r[j][key]) for r in eligible] for j in (0,1)]
        s,g=map(mean,values)
        sign=1 if key in LARGER else -1
        yield dict(metric=key,scenes=len(eligible),sg=s,go=g,sg_minus_go=s-g,ratio=s/g if g else '',
                   sg_better=sum(sign*(a-b)>0 for a,b in zip(*values)) if key not in ('points','map_mib','adapter_s') else '')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    pairs=[check(BASE/s,s) for s in ORDER]
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/'detail.csv',[item for pair in pairs for item in pair])
    save(a.out/'macro.csv',list(aggregate(pairs)))
