"""Verify and optionally resume the seven public TUM archives against local receipts."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tarfile

PREFIX = 'rgbd_dataset_freiburg'


def validate(path, row):
    if path.stat().st_size != int(row['archive_bytes']):
        raise ValueError('wrong archive length')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(4*1024*1024), b''):
            h.update(piece)
    if h.hexdigest() != row['sha256']:
        raise ValueError('archive hash differs from the measured input')


def main(args):
    with args.manifest.open(encoding='utf8') as f:
        registry = {r['scene']: r for r in csv.DictReader(f)}
    for name in args.scenes or list(registry):
        if name not in registry or not name.replace('_', '').isalnum():
            raise ValueError('unregistered scene')
        dst = args.root/(PREFIX+name)
        archive = dst.with_suffix('.tgz')
        if not archive.is_file() and args.fetch:
            args.root.mkdir(parents=True, exist_ok=True)
            partial = dst.with_suffix('.part')
            url = f'https://cvg.cit.tum.de/rgbd/dataset/freiburg{name[0]}/{archive.name}'
            if not partial.exists() or partial.stat().st_size < int(registry[name]['archive_bytes']):
                subprocess.run(['curl', '-fLSs', '--retry', '5', '--retry-all-errors',
                                '--connect-timeout', '15', '-C', '-', '-o', str(partial), url], check=True)
            validate(partial, registry[name])
            partial.rename(archive)
        else:
            validate(archive, registry[name])
        if args.fetch and not dst.exists():
            if not hasattr(tarfile, 'data_filter'):
                raise RuntimeError('need tarfile with data_filter support')
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=args.root) as temp:
                with tarfile.open(archive) as t:
                    for item in t:
                        if not (item.isdir() or item.isfile()) or not (
                                item.name == dst.name or item.name.startswith(dst.name+'/')):
                            raise ValueError('unexpected member')
                        t.extract(item, temp, filter='data')
                (Path(temp)/dst.name).rename(dst)
        if args.fetch:
            if not all((dst/f).is_file() for f in ('rgb.txt', 'depth.txt', 'groundtruth.txt')):
                raise ValueError('existing extraction incomplete')
            dst.with_suffix('.sha256').write_text(registry[name]['sha256']+'  '+archive.name+'\n')
            dst.with_suffix('.done').touch()
        print(name, 'verified', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('results/v3/bench/inputs.csv'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--fetch', action='store_true')
    p.add_argument('scenes', nargs='*')
    main(p.parse_args())
