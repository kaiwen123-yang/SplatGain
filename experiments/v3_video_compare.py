"""Local RGB readout of the native GOFusion renderer and matched SplatGain inputs."""
import argparse
import csv
from pathlib import Path
import shutil
from subprocess import Popen, PIPE
import cv2
import numpy as np


def ffmpeg():
    cmd = shutil.which('ffmpeg')
    if cmd:
        return cmd
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def crop(image):
    # Use only observed contrast to choose an illustrative zoom. Never used in scoring.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 150)
    strength = cv2.boxFilter(edges, cv2.CV_32F, (144, 108), normalize=False)
    y, x = np.unravel_index(strength[54:-54, 72:-72].argmax(), (372, 496))
    return int(x), int(y)


def write(a):
    cv2.setNumThreads(1)
    names = ['Observed RGB', 'SeedMap', 'D5 / 32 steps', 'GOFusion / '+a.version]
    paths = sorted(a.local.glob('*.jpg'), key=lambda f: int(f.stem))
    if not paths or {f.stem for f in paths} != {f.stem for f in a.external.glob('*.png')}:
        raise ValueError('exactly paired galleries required')
    cmd = [ffmpeg(), '-nostdin', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '1600x742', '-r', '1', '-i', '-', '-c:v', 'libx264', '-threads', '2',
           '-pix_fmt', 'yuv420p', '-crf', '18', '-r', '12', '-movflags', '+faststart', str(a.output)]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with Popen(cmd, stdin=PIPE) as proc:
        for path in paths:
            panels = list(np.split(cv2.imread(str(path)), 3, axis=1))
            panels.append(cv2.imread(str(a.external/(path.stem+'.png'))))
            if any(p is None or p.shape != (480, 640, 3) for p in panels):
                raise ValueError('input mismatch')
            canvas = np.full((742, 1600, 3), (25, 21, 19), np.uint8)
            def title(s, x, y, size=.58, color=(242, 242, 235)):
                cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
            gold = (75, 195, 252)
            title(f'SplatGain    /    TUM  {a.scene}    /    held view  {path.stem}', 20, 34, .85, (202, 223, 38))
            title('SUPPLIED POSES    /    ENDPOINT', 1240, 34)
            x, y = crop(panels[0])
            for j, (rgb, name) in enumerate(zip(panels, names)):
                u = 20+394*j
                title(f'0{j+1}     '+name, u, 75)
                ref = rgb.copy()
                cv2.rectangle(ref, (x, y), (x+143, y+107), gold, 2)
                canvas[90:375, u:u+380] = cv2.resize(ref, (380, 285), interpolation=cv2.INTER_AREA)
                patch = rgb[y:y+108, x:x+144]
                canvas[398:683, u:u+380] = cv2.resize(patch, (380, 285), interpolation=cv2.INTER_LINEAR)
            title('Aligned detail   /   144 x 108 px source crop   /   selected by observed contrast', 20, 722, .56, gold)
            title('Visual comparison only   /   different compute and point counts', 990, 722, .52)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoder failed')


def verify(path):
    cap = cv2.VideoCapture(str(path))
    count, rate = 0, cap.get(cv2.CAP_PROP_FPS)
    shape = None
    while True:
        ok, rgb = cap.read()
        if not ok:
            break
        if not rgb.size or (shape and rgb.shape != shape):
            raise ValueError('video shape changed')
        count += 1
        shape = rgb.shape
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count < 1 or count != expected or rate <= 0:
        raise ValueError('invalid video length')
    return dict(name=path.stem, frames=count, rate=rate, width=shape[1], height=shape[0],
                seconds=count/rate, bytes=path.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path)
    parser.add_argument('--external', type=Path)
    parser.add_argument('--version', default='complete DN')
    parser.add_argument('--scene')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', type=Path, nargs='+')
    args = parser.parse_args()
    if args.verify:
        rows = [verify(f) for d in args.verify for f in sorted(d.glob('*.mp4'))]
        with args.output.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        write(args)
        print(verify(args.output))
