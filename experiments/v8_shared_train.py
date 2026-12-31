"""Compare camera and primitive identity constraints with exactly the same training loop."""
from unittest.mock import patch
import os
import sys
import json
from experiments import v8_contact_train as previous
from experiments.v8_contact_data import source, stream, SITES, ALL
from experiments.v4_queue import ROOT, sha, run
from experiments.v4_controls import save
from experiments.v4_sources import read
from splatgain.v8_shared import links
from splatgain.v8_rendered import RenderedEditor


SETTINGS = {
    "shared":("joint","physical"), "piece":("joint","piece"),
    "pose":("joint","camera"), "surface":("joint","pieces_map"),
    "wrong":("joint","wrong"), "pool":("pool","physical"),
    "plain":("plain","physical"), "outer":("outer","physical"),
}
SEEDS = previous.SEEDS
HOME = ROOT/"shared_fit"
BASE_OBS = previous.observation


def graph_source(s, x, mode, steps=8):
    if s not in ALL:
        raise ValueError("not a development scene")
    t = stream(s)[0] if s in SITES else source(s)[0][0]
    x["axial"] = t[x["camera"],:3,2]
    x["graph"] = links(x,mode,iterations=steps)
    return x


def make(kind):
    return RenderedEditor(SETTINGS[kind][0],normalized=True).cuda()


def fit(kind,seed,**options):
    def source_data(s):
        pair,x,y = BASE_OBS(s)
        return pair,graph_source(s,x,SETTINGS[kind][1]),y
    def report(name,values):
        assert name == f"contact_fit_{kind}_{seed}"
        save(f"shared_fit_{kind}_{seed}",values)
    with patch.multiple(previous,HOME=HOME,make=make,observation=source_data,save=report):
        previous.fit(kind,seed,**options)


def restore(kind,seed):
    assert kind in SETTINGS and seed in SEEDS
    with patch.multiple(previous,KINDS=tuple(SETTINGS),HOME=HOME,make=make):
        return previous.restore(kind,seed)


def queue():
    jobs = {}
    for n in SEEDS:
        for k in SETTINGS:
            files = [f"shared_fit/{k}/{n}/{f}"for f in ("net.pt","state.pt","verified.json")]
            jobs[f"{n}_{k}"] = (set(),"v8_shared_train",[k,str(n)],[*files,f"results/shared_fit_{k}_{n}.csv"])
    run("shared_fit",jobs,6)
    for k in SETTINGS:
        for n in SEEDS:
            d = HOME/k/str(n)
            seal = json.loads((d/"verified.json").read_text())
            assert seal["net"]==sha(d/"net.pt") and seal["state"]==sha(d/"state.pt")
            assert seal["step"]==360 and seal["kind"]==k and seal["seed"]==n
    save("shared_fit",[r for n in SEEDS for k in SETTINGS for r in read(ROOT/f"results/shared_fit_{k}_{n}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        method,trial = sys.argv[1:]
        fit(method,int(trial))
    else:
        queue()
