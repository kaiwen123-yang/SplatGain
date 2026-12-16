"""Terminal joint ablation after C6 anchor revision and D5 optimization.

Use exactly the revised sensor poses and stable support identities. Every arm
sees a common frozen final map. When proposals collide the latest supporting
keyframe owns the edit. This postprocess is never scored as an online map.
"""
import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import torch

from experiments.s7_cross import low
from experiments.s8_joint import setup
from experiments.s9_report import save
from experiments.v3_learn_eval import load
from experiments.v3_map_seed import arrays, observation, queries, score_series
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, role
from splatgain.v3_learn import proposal
from splatgain.v3_learn_data import (DEV, move, packed, tensor, visibility, write_ready)
from splatgain.v3_learn_fit import solve


def packets_from_anchors(root,packets,model,data,sites):
    uid = data['uid']
    if len(uid)!=len(model.counts) or not np.all(np.diff(uid)>0):
        raise ValueError('invalid anchor identifiers')
    p = packed(model.field)
    old = None
    for j,(i,t,T) in enumerate(zip(data['anchor'],data['stamps'],data['T_wc'],strict=True)):
        if i<0 or i%8 or role(i,40)!='sensor' or t!=packets[i][0]:
            raise ValueError('anchor mismatch')
        frame = observation(root,packets[i],T)
        current = low(frame,T)
        if old is not None:
            lo,hi = data['indptr'][j:j+2]
            pixels = data['source_pixels'][lo:hi]
            support = data['support_ids'][lo:hi]
            if len(pixels)<sites:
                raise ValueError(f'not enough supports at {i}')
            rank = ((np.arange(sites)+.5)*len(pixels)/sites).astype(int)
            take = np.argsort(pixels,kind='stable')[rank]
            ids = np.searchsorted(uid,support[take])
            if not np.array_equal(uid[ids],support[take]) or len(np.unique(ids))!=len(ids):
                raise ValueError('unexpected support identities')
            n = model.counts[ids]
            born = data['source'][ids]==i
            meta = tensor(np.stack((born,np.log1p(n),1./n),1))
            x = dict(p=p[ids],ids=torch.from_numpy(ids),meta=meta,
                     cur=visibility(p,ids,current),old=visibility(p,ids,old))
            yield int(i),x
        old = current


def prepare(args,root,packets,model):
    args.cache.mkdir(exist_ok=False,parents=True)
    log = []
    with np.load(args.anchors,allow_pickle=False) as data:
        for index,x in packets_from_anchors(root,packets,model,data,(args.tokens-1)//5):
            torch.save(x,args.cache/f'{index:06d}.pt')
            sha = hashlib.sha256(data['uid'][x['ids'].numpy()].tobytes()).hexdigest()
            log.append(dict(scene=args.scene,index=index,sites=len(x['p']),uid_sha=sha))
    save(args.cache/'sites.csv',log)
    (args.cache/'digest').write_text(model.fingerprint+'\n')


def seal(args,model):
    if (args.cache/'digest').read_text().strip()!=model.fingerprint:
        raise ValueError('stale anchor cache')
    args.folder.mkdir(exist_ok=False,parents=True)
    methods = {k:None for k in args.controls}
    for item in args.checkpoint:
        name,src = item.split('=',1)
        if not re.fullmatch('[a-zA-Z0-9_]+',name) or name in methods or name=='seed':
            raise ValueError('invalid model label')
        methods[name] = Path(src)
    records = []
    paths = sorted(args.cache.glob('*.pt'))
    if len(paths)!=model.frames-1:
        raise ValueError('missing support packet')
    inputs = [move(torch.load(path,map_location='cpu',weights_only=True),args.device)
              for path in paths]
    ids = torch.cat([x['ids'].cpu() for x in inputs])
    _,reverse = np.unique(ids.numpy()[::-1],return_index=True)
    active = torch.from_numpy(len(ids)-1-reverse)
    sample = {k:torch.cat([x[k].cpu() for x in inputs])[active] for k in ('ids','p','meta')}
    for name,path in methods.items():
        state,logits,points = None,[],[]
        if path is not None:
            net,route,tokens = load(path,args.device)
            if tokens!=args.tokens:
                raise ValueError('positional budget mismatch')
        with torch.no_grad():
            for x in inputs:
                if path is None:
                    out = solve(x,name)
                else:
                    out = net(x,tokens,route,state)
                    state = out.memory if net.trained_recurrence else None
                logits.append(out.logits.cpu())
                points.append(proposal(x,out).cpu())
        new = torch.cat(points)[active]
        values = torch.cat(logits)[active]
        changed,_,stats = write_ready(model,sample,new,values,max_splits=len(active))
        changed.save(args.folder/f'{name}.npz')
        records.append(dict(scene=args.scene,arm=name,input_sha=model.fingerprint,
                            output_sha=changed.fingerprint,claims=len(ids),unique=len(active),
                            points=len(changed.counts),**stats))
        print(name,stats,flush=True)
    save(args.folder/'writes.csv',records)


def score(args,root,packets,model):
    variants = {'seed':arrays(model)}
    for path in sorted(args.folder.glob('*.npz')):
        variants[path.stem] = arrays(SeedMap.load(path))
    series = ((i,v,variants) for i,v in queries(root,packets))
    score_series(Tiled(args.device,build_dir='work/learn/build'),series,args.folder,'terminal')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','seal','score','run'))
    p.add_argument('--scene',choices=DEV,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--map',type=Path,required=True)
    p.add_argument('--anchors',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--controls',nargs='*',default=['analytic','adam','lm'])
    p.add_argument('--checkpoint',action='append',default=[])
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    setup()
    root = args.root/('rgbd_dataset_freiburg'+args.scene)
    packets = pairs(root)[0]
    model = SeedMap.load(args.map)
    if args.stage=='prepare':
        prepare(args,root,packets,model)
    if args.stage in ('seal','run'):
        seal(args,model)
    if args.stage in ('score','run'):
        score(args,root,packets,model)
