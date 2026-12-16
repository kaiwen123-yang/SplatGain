"""Build a separate given-pose catch-up diagnostic against the S8 pinned tree."""
from argparse import ArgumentParser
from pathlib import Path

from experiments.s8_trace_build import build


def allocate_next(src):
    marker = 'if(frame_){\n              frame_->vecDepthFrames.push_back(posedCameraMeasurements);'
    if src.count(marker) != 1:
        raise ValueError('changed camera queue')
    return src.replace(marker, """if (!frame_ && blocking_ && gtPoses_) {
            frameUpdater(currentStateUpdate);
            std::fprintf(stderr, "SG3 REOPEN %llu\\n",
                (unsigned long long) currentStateUpdate.timestamp.toNSec());
          }
          """+marker)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--install', required=True, type=Path)
    parser.add_argument('--target', required=True, type=Path)
    a = parser.parse_args()
    build(a.install.resolve(), a.target.resolve(), True, True, patch=allocate_next)
