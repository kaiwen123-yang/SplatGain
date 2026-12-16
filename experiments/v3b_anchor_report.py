"""Bundle same-trajectory ablations. A partial run cannot silently change the mean."""
from argparse import ArgumentParser
from pathlib import Path
from experiments.v3_bench import save,read


def run(source, scenes, target):
    target.mkdir(parents=True,exist_ok=False)
    for name in ('audit','writes','summary','views'):
        collected = []
        for s in scenes:
            support=None
            for arm in ['write','rigid','fixed','replay']:
                table = read(source/s/arm/(name+'.csv'))
                if not all((r['scene'],r['policy'])==(s,arm) for r in table):
                    raise ValueError('wrong branch')
                keys = [(r.get('index'),r.get('integrated'),r.get('projection'),r.get('status'),
                         r.get('valid'),r.get('channels'),r.get('queries'),r.get('rays')) for r in table]
                if support is not None and keys!=support:
                    raise ValueError('support differs')
                support=keys
                collected.extend(table)
        save(target/(name+'.csv'),collected)
        print(name,len(collected))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('scenes',nargs='+')
    a=p.parse_args()
    run(a.source,a.scenes,a.target)
