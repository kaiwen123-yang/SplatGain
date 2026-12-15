"""Copy just the online inputs, audited code and frozen models to a fresh Linux directory."""
from pathlib import Path
import argparse
import shutil
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def stage(dest):
    dest.mkdir(exist_ok=False, parents=True)
    checks = {}
    def copy(rel, source=None):
        src, out = (ROOT / (source or rel)).resolve(), (dest / rel).resolve()
        if not src.is_relative_to(ROOT) or not out.is_relative_to(dest.resolve()):
            raise ValueError("Path escape")
        out.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, out)
        digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
        checks[str(rel)] = digest(out)
        if checks[str(rel)] != digest(src):
            raise ValueError("Bad copy")
    for scene in ("bonn", "vista", "vista_new", "vista_b3"):
        d = Path("work/real") / scene
        src = Path("work/b2/extra/vista_new") if scene == "vista_new" else d
        if scene == "vista_b3":
            src = Path("work/b3/extra/vista_b3")
        if scene in ("vista_new", "vista_b3") and not (ROOT / src / "sequence.json").is_file():
            continue
        copy(d/"sequence.json", src/"sequence.json")
        meta = json.loads((ROOT/src/"sequence.json").read_text(encoding="utf8"))
        for frame in meta["frames"]:
            if frame["role"] == "map":
                for k in ("rgb", "depth"):
                    copy(d/frame[k], src/frame[k])
    for subdir in ("src", "results/b2/models", "results/b3/models"):
        for p in (ROOT / subdir).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".cu", ".cpp", ".json"):
                copy(p.relative_to(ROOT))
    copy(Path("experiments/b2_timing.py"))
    (dest/"stage_hashes.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf8")
    print("Staged", len(checks), "files. No held-out images or depth.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    stage(ap.parse_args().dest)
