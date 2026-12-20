"""Extract frozen development inputs without labels, proposals, or future views."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

import torch


def export(frozen):
    data={}
    for scene,count in [('desk',14),('xyz',19)]:
        root=frozen/scene
        with (root/'manifest.csv').open() as f:
            manifest=list(csv.DictReader(f))
        if len(manifest)!=count:
            raise ValueError('wrong development windows')
        for r in manifest:
            i=int(r['index'])
            if i%40!=32 or r['scene']!='1_'+scene:
                raise ValueError('nondevelopment sample')
            raw=torch.load(root/f'proposals_{i}.pt',weights_only=True,map_location='cpu')
            x=raw['x']
            if set(x)!={'ids','p','meta','cur','old'} or len(x['ids'])!=204:
                raise ValueError('wrong permissions')
            if sha256(x['ids'].numpy().tobytes()).hexdigest()!=r['ids_sha']:
                raise ValueError('candidate mismatch')
            data[scene,i]=dict(sensor=x,identity=r['ids_sha'],prefix=r['input_sha'])
    if len(data)!=33:
        raise ValueError('nonunique windows')
    torch.save(data,sys.stdout.buffer)


if __name__=='__main__':
    export(Path(sys.argv[1]))
