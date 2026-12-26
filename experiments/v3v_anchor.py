"""Rebuild and rescore DDD from scratch before comparing a new writer."""
from pathlib import Path

from experiments import v3t_eval as ev
from experiments.v3h_stream_report import publish, read


def check():
    import os
    out = Path(__file__).resolve().parents[1] / "results"
    os.chdir(ev.DATA)
    ev.JOBS = [("anchor", 0)]
    assert all((ev.DATA / f"maps/{s}/anchor_0/done.json").exists() for s in ev.SCENES)
    ev.run(0, 1)
    rows = []
    for row in read(out / "v3u/anchors.csv"):
        s = row["scene"]
        summary, = read(ev.DATA / f"scores/{s}/anchor_0/summary.csv")
        assert all(summary[k] == v for k, v in row.items())
        mask = Path(f"scores/{s}/anchor_0/correct.bin")
        assert mask.read_bytes() == (Path(os.environ["VU"]) / "run" / mask).read_bytes()
        rows.append(row)
    assert len(rows) == len(ev.SCENES) == 7
    publish(out / "v3v", "anchors", rows)
    print("Verified all seven maps and masks against v3u.")


if __name__ == "__main__":
    check()
