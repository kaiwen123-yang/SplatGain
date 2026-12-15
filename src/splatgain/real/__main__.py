"""python -m splatgain.real capture|score|run SEQUENCE ARCHIVE [options]."""
import argparse
from pathlib import Path

from .mapping import Config, capture
from .replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("capture", "score", "run"))
    p.add_argument("sequence", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--details", type=Path, help="per-view scores in a new local directory")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--event", type=int, help="zero-based event index")
    p.add_argument("--omit", type=int, nargs="*", help="omit these 0-based optional splat IDs (empty = placebo)")
    p.add_argument("--stride", type=int)
    p.add_argument("--quota", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--horizon", type=int)
    a = p.parse_args()
    flags = {k: v for k, v in vars(a).items() if k in Config.__dataclass_fields__ and v is not None}
    if a.command == "score" and flags:
        p.error("Replay uses the captured configuration")
    if a.command == "capture" and any(x is not None for x in (a.event, a.omit, a.output, a.details)):
        p.error("Scoring options are not used during capture")
    if a.command != "capture" and (a.output is None or a.output.exists()):
        p.error("Specify a fresh --output file")
    if a.details and a.details.exists():
        p.error("--details must be a fresh path")
    if a.command in ("capture", "run"):
        info = capture(a.sequence, a.archive, Config(**flags))
        print(f"Captured {len(info['events'])} transactions; {len(info['query_ids'])} query views")
    if a.command != "capture":
        Replay(a.sequence, a.archive, a.device).run(a.output, a.event, a.omit, a.details)


if __name__ == "__main__":
    main()
