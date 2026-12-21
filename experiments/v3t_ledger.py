"""Rebuild derivative source arrays and require exact v3r anchor and sensor counts."""
from pathlib import Path
import sys,os
from experiments.v3i_build import run
from experiments.v3j_protocol import keep,verify
from experiments.v3h_render import digest

def restore(n):
    base=Path(os.environ['BASE'])/'boards'/str(n)/'input'
    origin=Path(os.environ['COR'])
    folder=origin/'paths'/str(n)
    expected=origin/'maps'/str(n)
    assert verify(folder)[0]['fold']==n
    base.mkdir(exist_ok=True,parents=True)
    if not (base/'pack').exists():(base/'pack').symlink_to(expected/'pack')
    assert (base/'pack').samefile(expected/'pack')
    out=base/'ledger'
    if not out.exists():run(folder,folder/'frames',folder/'prior.npz',folder/'track.npz',out,1,fold=n)
    for part in ('ledger.csv','sealed.json'):assert digest(out/part)==digest(expected/'ledger'/part)
    assert {p.stem for p in out.glob('*.npz')}=={str(i) for i in keep(n)[1::3]}
    print('verified',n,len(keep(n))//3,digest(out/'ledger.csv'))
if __name__=='__main__':restore(int(sys.argv[1]))
