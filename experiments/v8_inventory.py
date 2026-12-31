"""Recount the publicly reproducible history up to the last v7 commit, using Git bytes only."""
import argparse
import ast
import collections
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess

REV = "b8bde6530b7c32a2847884e1e5dd42ef170f80d7"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/v8/history.csv"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def census():
    groups = collections.defaultdict(collections.Counter)
    entries = git("ls-tree", "-rzl", REV).split(b"\0")
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for entry in entries:
            if not entry:
                continue
            head, path = entry.split(b"\t", 1)
            _, kind, oid, size = head.split()
            assert kind == b"blob"
            reader.stdin.write(oid + b"\n")
            reader.stdin.flush()
            assert reader.stdout.readline().split() == [oid, kind, size]
            body = reader.stdout.read(int(size))
            assert reader.stdout.read(1) == b"\n"
            assert hashlib.sha1(kind + b" " + size + b"\0" + body).hexdigest() == oid.decode()
            p = Path(path.decode())
            name = "/".join(p.parts[:2]) if p.parts[0] in ("results", "logs") else p.parts[0]
            row = groups[name]
            row["files"] += 1
            row["bytes"] += len(body)
            if p.suffix == ".gz":
                body = gzip.decompress(body)
                p = p.with_suffix("")
            if p.suffix in (".png", ".jpg", ".mp4"):
                row["media"] += 1
                continue
            s = body.decode("utf-8-sig")
            if p.suffix == ".py":
                row["python_lines"] += len(s.splitlines())
                tree = ast.parse(s, filename=p.as_posix())
                row["test_defs"] += sum(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                                        and x.name.startswith("test_") for x in ast.walk(tree))
            elif p.suffix == ".csv":
                table = csv.reader(io.StringIO(s, newline=""))
                header = next(table, [])
                row["tables"] += 1
                for fields in table:
                    assert len(fields) == len(header), p
                    row["data_rows"] += 1
            elif p.suffix == ".md":
                row["sections"] += sum(line.startswith("## ") for line in s.splitlines())
            elif p.suffix == ".json":
                json.loads(s)
                row["json"] += 1
        reader.stdin.close()
        if reader.wait():
            raise RuntimeError("git cat-file did not complete")
    totals = sum(groups.values(), collections.Counter())
    assert (totals["files"], totals["bytes"], totals["data_rows"]) == (6621, 834418032, 1556153)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    keys = ("files", "bytes", "tables", "data_rows", "json", "python_lines", "test_defs", "sections", "media")
    w.writerow(("group", *keys))
    for group, row in [*sorted(groups.items()), ("TOTAL", totals)]:
        w.writerow((group, *(row[k] for k in keys)))
    print(REV, git("rev-list", "--count", REV).decode().strip(), dict(totals))
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    if parser.parse_args().check:
        assert census() == DEST.read_text(encoding="utf-8")
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_bytes(census().encode())
