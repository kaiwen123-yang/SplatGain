"""Read the frozen handoff and reproduce the checks motivating the next controlled study."""
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

START = "1221ee71f464aa7956a1d4929cdbbf816b5daffc"
SIDE = ("04ba2e70d33f2362a9ae92254dc9ad7fc221c665",
        "53cf4e25161812efbc09ff54271357c4cb9c0d21",
        "faa359fe39bd18170eb4bbf58cbf2f0210e178cb")
SCENES = ("1_desk", "1_desk2", "1_xyz", "1_room")


def git(*args):
    return subprocess.check_output(["git", *args])


def history():
    # Tags and the remaining remote tips are ancestors of these four tips.
    ids = sorted(set(x.split(b" ", 1)[0] for x in git(
        "rev-list", "--objects", START, *SIDE).splitlines()))
    size, counts, fingerprint = Counter(), Counter(), hashlib.sha256()
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        for oid in ids:
            process.stdin.write(oid + b"\n")
            process.stdin.flush()
            obj, kind, n = process.stdout.readline().split()
            data = process.stdout.read(int(n))
            assert process.stdout.read(1) == b"\n" and len(data) == int(n)
            sha = hashlib.sha1(kind + b" " + n + b"\0")
            sha.update(data)
            assert oid == obj == sha.hexdigest().encode()
            fingerprint.update(obj + hashlib.sha256(data).digest())
            size[kind.decode()] += len(data)
            counts[kind.decode()] += 1
        process.stdin.close()
        assert process.wait() == 0
    files = git("ls-tree", "-rlz", START).split(b"\0")[:-1]
    return dict(tip=START, main=int(git("rev-list", "--count", START)),
                reachable=counts, uncompressed=size, manifest=fingerprint.hexdigest(),
                files=len(files), bytes=sum(int(x.split(b"\t")[0].split()[-1]) for x in files))


def rows(path):
    text = git("show", START + ":results/" + path + ".csv").decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def video():
    data = rows("v3y/film_views")
    assert len(data) == len({(r["scene"], r["index"]) for r in data}) == 368
    result = {}
    for scene in (*SCENES, "dev"):
        part = [r for r in data if r["scene"] in (SCENES if scene == "dev" else (scene,))]
        sums = {k: sum(int(r[k]) for r in part) for k in ("valid", "fix", "harm", "net")}
        assert all(int(r["fix"]) - int(r["harm"]) == int(r["net"]) for r in part)
        result[scene] = dict(**sums, views=len(part), positive=sum(int(r["net"]) > 0 for r in part),
                             pp=100 * sums["net"] / sums["valid"])
    return result


def mechanisms():
    q = rows("v3aa/matched_views")
    interventions = {}
    for label in sorted(set(row["arm"] for row in q)):
        items = [row for row in q if row["arm"] == label]
        assert len(items) == len({(r["seed"], r["scene"], r["index"]) for r in items}) == 243
        interventions[label] = dict(changed=sum(int(row["changed_tiles"]) > 0 for row in items),
                                    gain=sum(int(row["signed_gain"]) for row in items),
                                    harm=sum(int(row["signed_harm"]) for row in items))
    scores = rows("v3ae/scores")
    evidence = {}
    for arm in sorted(set(r["arm"] for r in scores)):
        z = [r for r in scores if r["arm"] == arm]
        assert len(z) == 4 and set(r["scene"] for r in z) == set(SCENES)
        assert sum(int(r["views"]) for r in z) == 81
        evidence[arm] = {k: mean(float(r[k]) for r in z) for k in (
            "ok10_pct", "r3_ok10_pct", "r3_paired_f1_pct", "r7_paired_f1_pct",
            "r3_side_false_pct", "miss_pct")}
    return dict(matched=interventions, silhouette=evidence)


if __name__ == "__main__":
    assert __debug__, "run without -O"
    print(json.dumps(dict(video=video(), **mechanisms(), history=history()),
                     sort_keys=True, indent=2, allow_nan=False))
