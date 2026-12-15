"""Create a private, linked copy of every paired pixel report. No web server."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.dashboard import build_html
from splatgain.real.inspect_event import inspect_event
from splatgain.real.replay import Replay
from splatgain.real.verify import audit, load


def export(items, output):
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for idx, (sequence, archive, report_path) in enumerate(items):
        report = load(report_path)
        audit(report)
        replay = Replay(sequence, archive, report["device"])
        if (replay.seq.sha != report["sequence_sha256"] or
                report["query_hashes"] != {q.uid: q.fingerprint for q in replay.queries}):
            raise ValueError("Different input sequence or queries")
        directory = output / "pixels" / str(idx)
        directory.mkdir(parents=True)
        for row in report["events"]:
            i = row["index"]
            if replay.records[i]["after"] != row["after"]:
                raise ValueError("Wrong map snapshot")
            page = inspect_event(sequence, archive, i, device=report["device"], cached_replay=replay,
                                 expected=row["scores"]["paired"]["10cm"]["regions"]["full"])
            (directory / f"{i}.html").write_text(page, encoding="utf8")
            print(report["name"], i, "verified", flush=True)
        reports.append(report)
    (output / "index.html").write_text(build_html(reports, linked_pixels=True), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", nargs=3, action="append", required=True, metavar=("INPUT", "ARCHIVE", "REPORT"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    export(a.set, a.out)
