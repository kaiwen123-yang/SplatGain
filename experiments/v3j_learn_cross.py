"""Two exact crossed writes per matched decision. No parameter tuning."""
from argparse import ArgumentParser
from math import log10
from pathlib import Path
from statistics import mean

from experiments.v3h_stream_report import publish, read


ARMS = ('joint','distribution')
SEEDS = (11,29,47)
SCENES = ('desk','xyz')
CASES = ('direct','shared','exclusive','network')


def cross(direct, learned, reversible, budget=64):
    """Swap shared-ID alternatives separately from the exclusive-ID bundles."""
    import torch
    shared = direct['act'].bool() & learned['act'].bool()
    def swap(outside, inside):
        result = {}
        for k in ('act','points','revoke','defer','logits'):
            mask = shared if outside[k].ndim==1 else shared[:,None]
            result[k] = torch.where(mask,inside[k],outside[k])
        a = result['act']
        if (int(a.bool().sum())!=budget or not torch.equal(a==1,result['revoke'])
                or not torch.equal(a.bool().long(), result['logits'].argmax(1))
                or result['defer'].any() or (result['revoke']&~reversible).any()
                or int(a.min())<0 or int(a.max())>4):
            raise ValueError('invalid crossed action or source')
        return result
    return (swap(direct,learned), swap(learned,direct),
            int((shared & (direct['act']!=learned['act'])).sum()),budget-int(shared.sum()))


def evaluate(mm, out, shards):
    import cv2
    import numpy as np
    import torch
    from experiments.v3i_learn_hard import write
    from experiments.v3j_learn_hard import load, quality, file_sha
    from splatgain.seedmap import SeedMap
    from splatgain.v3_learn_data import packed, project, sensor_stream
    from splatgain.v3b_learn import support
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    state = load(Path('dev_state.pt'))
    dev = load(Path('dev.pt'))
    data = {}
    for arm, folder, name in [('joint',out,'decisions'),('distribution',out/'exploratory','dist_decisions')]:
        for record in read(folder/'decisions.csv'):
            method, seed = record['arm'], int(record['seed'])
            if method not in ('direct',arm):
                continue
            path = Path(name)/f'{method}_{seed}.pt'
            if file_sha(path)!=record['decisions_sha256']:
                raise ValueError('not the original decisions')
            entry = load(path)
            if ((entry['arm'],entry['seed'])!=(method,seed) or set(entry['decisions'])!=set(state)):
                raise ValueError('wrong identity or case list')
            data[arm,method,seed] = entry['decisions']
    crossed = {}
    for key, packet in state.items():
        if key[2]!=mm:
            continue
        direct = data['joint','direct',0][key]
        if any(not torch.equal(v,data['distribution','direct',0][key][k]) for k,v in direct.items()):
            raise ValueError('direct mismatch')
        for arm in ARMS:
            for seed in SEEDS:
                learned = data[arm,arm,seed][key]
                crossed[key,arm,seed] = cross(direct,learned,packet['revision'][:,9].bool())
    if len(crossed)!=198:
        raise ValueError('wrong intervention count')
    # No frame or future observation is opened before both hybrids are fixed.
    for scene in SCENES:
        track = Path('tracks')/f'1_{scene}.csv'
        frames = dict(sensor_stream(Path('data'),'1_'+scene,track,train=False))
        folder = Path('frozen')/scene
        late = load(Path('sources')/f'{scene}_witness.pt')
        src = load(Path('sources')/f'{scene}.pt')
        for row in read(folder/'manifest.csv'):
            i = int(row['index'])
            key = (scene,i,mm)
            model = SeedMap.load(folder/f'map_{i}.npz')
            original = packed(model.field)
            ids = state[key]['ids']
            rev = state[key]['revision']
            x = dict(dev[scene,i]['sensor'],p=state[key]['p'])
            if (row['input_sha']!=model.fingerprint or not torch.equal(x['ids'],ids)
                    or not torch.equal(ids,src[i]['ids']) or not torch.equal(rev[:,9].bool(),src[i]['count']>1)
                    or not torch.equal(x['p'][:,:3],original[ids,:3]+rev[:,:3])
                    or not torch.equal(x['p'][:,3:],original[ids,3:])):
                raise ValueError('wrong origin of hybrid')
            views = [frames[i+h*8] for h in (1,2,4) if frames.get(i+h*8) is not None]
            future = [(v,project(original,v)[0][ids.numpy()],label)
                      for v,label in zip(views,late[i],strict=True)]
            if not all(np.allclose(v.pose,label['T'].numpy()) for v,_,label in future):
                raise ValueError('posterior camera mismatch')
            seen = torch.stack([support(v) for _,_,v in future])
            model.field.center[ids] = x['p'][:,:3]
            base, ref = quality(packed(model.field),future)
            results = []
            for arm in ARMS:
                for seed in SEEDS:
                    a,b,swaps,replacements = crossed[key,arm,seed]
                    for label, plan in (('shared',a),('exclusive',b)):
                        p, counts, _ = write(model,x,rev,plan,src[i]['prior'])
                        value, metrics = quality(p,future)
                        if (counts['edited']!=64 or counts['drop'] or counts['split']
                                or len(p)!=len(original) or ref['rays']!=metrics['rays']):
                            raise ValueError('edit, size or denominator mismatch')
                        utility = ((base-value)*seen).sum(0)/seen.sum(0).clamp_min(1)
                        results.append(dict(scene=scene,index=i,magnitude_mm=mm,arm=arm,seed=seed,
                                            branch=label,swaps=swaps,replacements=replacements,
                                            edited=counts['edited'],revoke=int(plan['revoke'].sum()),
                                            valid=int(seen.any(0).sum()),gain_sum=float(utility.double().sum()),
                                            **metrics,**{'base_'+k:v for k,v in ref.items()}))
            shards.mkdir(exist_ok=True,parents=True)
            publish(shards,f'{scene}_{i}_{mm}',results)
            print('complete',mm,scene,i,flush=True)


def metrics(rows):
    def total(k):
        return sum(float(r[k]) for r in rows)
    return dict(gain=total('gain_sum')/total('valid'),
                depth_mm=-1000.*total('z_abs_m')/total('hits'),
                ok10_pp=100.*total('ok10')/total('rays'),
                db=10.*log10(3.*total('rays')/total('rgb_sse')))


def effects(scores):
    """Both intervention orders, averaged. Signs are positive for improvement."""
    d,a,b,l = (scores[k] for k in CASES)
    shared = .5*((a-d)+(l-b))
    exclusive = .5*((b-d)+(l-a))
    if abs(shared+exclusive-(l-d))>1.e-9:
        raise ValueError('nonadditive attribution')
    return dict(total=l-d, shared=shared, exclusive=exclusive, interaction=l-a-b+d)


def summarize(detail, out):
    expected = {}
    data = {}
    for arm,folder in zip(ARMS,(out,out/'exploratory'),strict=True):
        for r in read(folder/'hard_detail.csv'):
            if r['arm'] in ('direct',arm):
                key = (arm,r['scene'],int(r['index']),int(r['magnitude_mm']),int(r['seed']))
                expected[key] = r
    for r in detail:
        arm,scene,i,mm,seed = r['arm'],r['scene'],int(r['index']),int(r['magnitude_mm']),int(r['seed'])
        ref = expected[arm,scene,i,mm,seed]
        if (r['branch'] not in ('shared','exclusive') or int(r['edited'])!=64 or not 0<=int(r['revoke'])<=64
                or int(r['swaps'])+2*int(r['replacements'])!=int(ref['changed_vs_direct'])
                or any(r[k]!=ref[k] for k in ('valid','rays','base_hits','base_z_abs_m','base_rgb_sse'))):
            raise ValueError('crossed group does not share its endpoint support or identities')
        key = (arm,scene,i,mm,seed,r['branch'])
        if key in data:
            raise ValueError('duplicate hybrid')
        data[key] = r
    if len(data)!=1188:
        raise ValueError('incomplete cross')
    cells = []
    for arm in ARMS:
        for mm in (0,15,40):
            for seed in SEEDS:
                for scene in SCENES:
                    dates = sorted(i for m,s,i,n,t in expected if (m,s,n,t)==(arm,scene,mm,seed))
                    if len(dates)!={'desk':14,'xyz':19}[scene]:
                        raise ValueError('missing endpoint')
                    group = dict(direct=[expected[arm,scene,i,mm,0] for i in dates],
                                 network=[expected[arm,scene,i,mm,seed] for i in dates])
                    for name in ('shared','exclusive'):
                        group[name] = [data[arm,scene,i,mm,seed,name] for i in dates]
                    values = {k:metrics(rows) for k,rows in group.items()}
                    row = dict(arm=arm,magnitude_mm=mm,scene=scene,seed=seed,
                               swaps=sum(int(r['swaps']) for r in group['shared']),
                               replacements=sum(int(r['replacements']) for r in group['shared']))
                    for metric in values['direct']:
                        fx = effects({k:v[metric] for k,v in values.items()})
                        row.update({metric+'_'+k:v for k,v in fx.items()})
                    cells.append(row)
    macro = []
    for arm in ARMS:
        for mm in (0,15,40):
            group = [r for r in cells if r['arm']==arm and r['magnitude_mm']==mm]
            row = dict(arm=arm,magnitude_mm=mm)
            for k in list(group[0])[4:]:
                row[k] = (sum if k in ('swaps','replacements') else mean)(r[k] for r in group)
            macro.append(row)
    return cells,macro


def report(out,shards):
    detail = [r for path in sorted(shards.glob('*.csv')) for r in read(path)]
    cells,macro = summarize(detail,out)
    publish(out,'cross_detail',detail)
    publish(out,'cross_cells',cells)
    publish(out,'cross_macro',macro)
    print('verified',len(detail),'new physical writes')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--mm',type=int,choices=(0,15,40))
    p.add_argument('--out',type=Path,default=Path('results/v3j/learn'))
    p.add_argument('--shards',type=Path,default=Path('cross'))
    a=p.parse_args()
    if a.mm is None:
        report(a.out,a.shards)
    else:
        import torch
        with torch.no_grad():
            evaluate(a.mm,a.out,a.shards)
