"""Collect, score, verify and browse real data. WSL / Linux, CPU or CUDA."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.dashboard import build_html
from splatgain.real.mapping import Config, capture, save_json
from splatgain.real.probe import profile
from splatgain.real.replay import Replay
from splatgain.real.verify import audit, check


def run(sequence, out, device, probes, repeat, cfg):
    print(f"Capturing {sequence} -> {out}", flush=True)
    manifest = capture(sequence, out / "archive", cfg)
    replay = Replay(sequence, out / "archive", device)
    report = replay.run(out / "report.json", details=out / "views")
    status = audit(report, out / "views")
    if probes:
        folder = out / "probes"
        folder.mkdir()
        total = 0
        for i, e in enumerate(report["events"]):
            single = profile(replay, i)
            expected = e["scores"]["paired"]["10cm"]["regions"]["full"]
            check(single["joint"]["transitions"] == expected["transitions"], "group drift")
            total += len(single["points"])
            save_json(folder / f"{i:05d}.json", single)
            print(f"Event {i}: cumulative individual removals {total}", flush=True)
        status["leave_one_out"] = total
    if repeat:
        again = capture(sequence, out / "repeat", cfg)
        for key in ("sequence_sha256", "query_ids", "config"):
            check(manifest[key] == again[key], "changed sequence")
        for a, b in zip(manifest["events"], again["events"], strict=True):
            for key in ("input_hash", "before", "action", "after"):
                check(a[key] == b[key], "nonrepeatable motion, proposal or map")
        status["repeat_capture"] = True
    save_json(out / "verified.json", status)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequences", nargs="+", type=Path, help="one or more sequence.json manifests")
    p.add_argument("--out", required=True, type=Path, help="fresh experiment directory")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--probes", action="store_true", help="delete each optional point independently")
    p.add_argument("--repeat", action="store_true", help="independent second capture")
    for key in ("stride", "quota", "steps", "horizon"):
        p.add_argument("--" + key, type=int, default=getattr(Config(), key))
    args = p.parse_args()
    cfg = Config(**{k: getattr(args, k) for k in ("stride", "quota", "steps", "horizon")})
    cfg.validate()
    if args.out.exists():
        p.error("Choose a new directory. Existing results will not be replaced.")
    args.out.mkdir(parents=True)
    reports = []
    for idx, src in enumerate(args.sequences):
        reports.append(run(src, args.out / f"sequence_{idx:02d}", args.device,
                           args.probes, args.repeat, cfg))
    dest = args.out / "events.html"
    dest.write_text(build_html(reports), encoding="utf8")
    print("Verified", sum(len(r["events"]) for r in reports), "events.", dest)


if __name__ == "__main__":
    main()
