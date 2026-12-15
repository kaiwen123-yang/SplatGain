"""Vary only the per-frame addition budget. No query input."""
import argparse
from pathlib import Path

from s1_hires_input import build, CLIPS, ROOT, SeedMap, torch


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"work")
    p.add_argument("--receipts",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True,exist_ok=False)
    for budget in (768,3072):
        dest = args.folder/str(budget)
        dest.mkdir()
        for name in CLIPS:
            build(args.root,args.receipts,dest,name,mapper=SeedMap(max_additions=budget))
            restored = SeedMap.load(dest/name/"final.npz")
            if restored.max_additions != budget:
                raise AssertionError("checkpoint lost its budget")
