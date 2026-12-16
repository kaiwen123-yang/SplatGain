"""Selective academic-use download of NICE-SLAM's rendered office2. No original meshes.

Pin the archive by length, central directory structure, and range boundaries.
Each extracted file is verified with the publisher's ZIP CRC. Retry-After is
honoured. Re-running continues from the durable byte offsets, without re-fetching
a scene already available. No ground-truth data is exported to the online API.
"""
import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import shutil
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from zipfile import ZipFile

URL = 'https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip'
SIZE = 12442855671
CENTRAL = 12439132941
END = 1518530096


def fetch(path, start, stop):
    for trial in range(10):
        current = start+(path.stat().st_size if path.is_file() else 0)
        if current == stop:
            return
        if current > stop:
            raise ValueError('unexpected range on disk')
        req = Request(URL, headers={'Range': f'bytes={current}-{stop-1}', 'Accept-Encoding': 'identity'})
        try:
            with urlopen(req, timeout=90) as reply:
                if reply.status != 206 or reply.headers.get('Content-Range') != f'bytes {current}-{stop-1}/{SIZE}':
                    raise ValueError('unexpected source archive or server lacks range support')
                with path.open('ab') as dst:
                    shutil.copyfileobj(reply, dst, length=1024*1024)
        except HTTPError as exc:
            if exc.code not in (429, 502, 503, 504):
                raise
            time.sleep(max(30, int(exc.headers.get('Retry-After', 30))))
        except (URLError, TimeoutError, ConnectionError):
            time.sleep(30)
    if not path.is_file() or path.stat().st_size != stop-start:
        raise RuntimeError('incomplete transfer, resume by rerunning')


def unpack(folder):
    header, payload = folder/'central', folder/'office2.data'
    if header.stat().st_size != SIZE-CENTRAL or payload.stat().st_size != END:
        raise ValueError('truncated section')
    # The central directory is stored separately. Read the local records from
    # the first section, restoring the original offsets for zip64 validation.
    with ZipFile(header) as z, payload.open('rb') as data:
        members = z.infolist()
        last = members[4004].header_offset+CENTRAL
        if len(members) != 32035 or last != END:
            raise ValueError('unexpected member layout')
        z.fp.close()
        z.fp = data
        for info in members[1:4004]:
            name = PurePosixPath(info.filename)
            if (name.parts[:2] != ('Replica', 'office2') or '..' in name.parts
                    or '\\' in info.filename or info.file_size > 8_000_000):
                raise ValueError('unrecognized archive member')
            info.header_offset += CENTRAL
            if info._end_offset is not None:
                info._end_offset += CENTRAL
            z.extract(info, folder)
    (folder/'office2.done').touch()


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', required=True, type=Path)
    p.add_argument('--fetch', action='store_true')
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        fetch(a.folder/'central', CENTRAL, SIZE)
        fetch(a.folder/'office2.data', 0, END)
        unpack(a.folder)
    from splatgain.v3.datasets import replica_pairs, poses
    root = a.folder/'Replica/office2'
    records, counts = replica_pairs(root)
    ref = poses(root, [r[0] for r in records])
    if len(records) != 2000 or len(ref) != len(records):
        raise ValueError('incomplete office2')
    print(counts, digest(root/'traj.txt'))
