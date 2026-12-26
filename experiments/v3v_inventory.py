"""Read every Git object reachable from the eight branches and three tags at the handoff."""
from collections import Counter
from pathlib import Path
import ast
import csv
import hashlib
import io
import subprocess as sp

SNAPSHOT = ("c66153fb7178d11b05a15a5bf0beb222c56414c9", "04ba2e70d33f2362a9ae92254dc9ad7fc221c665",
            "53cf4e25161812efbc09ff54271357c4cb9c0d21", "faa359fe39bd18170eb4bbf58cbf2f0210e178cb",
            "571f6846fcd4f2f0c0ba713fa00705b1fa646cf3", "9a41009cce8c81cc84f5380c84aa302a97556304",
            "9bbd94e8a6afda539e15d2f3558bc22bfc2f89b8", "a7e5c151e13bf5a0fd2c9f9ff7a946b65048d238",
            "2c656b371581ef3c067ace899c3e1c04b0809836")
OUT = Path(__file__).resolve().parents[1] / "results/v3v"


def git(*args):
    return sp.check_output(["git", *args])


def inventory():
    paths = {}
    for line in git("ls-tree", "-rlz", SNAPSHOT[0]).split(b"\0")[:-1]:
        meta, name = line.split(b"\t", 1)
        _, kind, oid, size = meta.split()
        assert kind == b"blob"
        paths.setdefault(oid, []).append((name.decode(), int(size)))
    counts, sizes, by_type = Counter(), Counter(), Counter()
    listing = []
    with sp.Popen(["git", "cat-file", "--batch"], stdin=sp.PIPE, stdout=sp.PIPE) as p:
        for row in git("rev-list", "--objects", *SNAPSHOT).splitlines():
            oid = row.split(b" ", 1)[0]
            p.stdin.write(oid + b"\n")
            p.stdin.flush()
            obj, kind, length = p.stdout.readline().split()
            data = p.stdout.read(int(length))
            assert p.stdout.read(1) == b"\n" and len(data) == int(length)
            h = hashlib.sha1(kind + b" " + length + b"\x00")
            h.update(data)
            assert h.hexdigest().encode() == oid == obj
            counts[kind] += 1
            sizes[kind] += len(data)
            for name, size in paths.pop(oid, []):
                assert size == len(data)
                ext = Path(name).suffix
                lines = tests = rows = ""
                if b"\x00" not in data:
                    doc = data.decode("utf-8-sig")
                    lines = len(doc.splitlines())
                    if ext == ".py":
                        tests = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and n.name.startswith("test_") for n in ast.walk(ast.parse(doc)))
                    if ext == ".csv":
                        rows = max(0, sum(1 for _ in csv.reader(io.StringIO(doc))) - 1)
                by_type[ext] += 1
                listing.append([name, oid.decode(), size, lines, tests, rows])
        p.stdin.close()
        assert p.wait() == 0
    assert not paths
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "inventory.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "oid", "bytes", "lines", "test_definitions", "csv_rows_after_header"])
        w.writerows(sorted(listing))
    with (OUT / "objects.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "count", "bytes"])
        for k in sorted(counts):
            w.writerow([k.decode(), counts[k], sizes[k]])
    print("HEAD", len(listing), sum(x[2] for x in listing), by_type)
    print("tests", sum(x[4] or 0 for x in listing), "CSV records", sum(x[5] or 0 for x in listing))
    print("reachable", counts, sum(sizes.values()))


if __name__ == "__main__":
    inventory()
