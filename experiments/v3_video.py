"""Local-only held-view films, with the identical camera and denominator per panel."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import Popen, PIPE
import numpy as np
import cv2

from experiments.v3_map_seed import arrays, observation, setup, Tiled, SeedMap
from experiments.v3_map_projection import bounded_field
from experiments.v3_bench import save, read, reference_transform
from splatgain.v3.tum import pairs, poses, role, verify_track
from splatgain.v3.metrics import image_scores

PAPER = (242, 243, 240)
GREEN = (202, 223, 38)
RED = (97, 96, 245)
GOLD = (69, 193, 252)


def text(a, label, x, y, size=.55, color=PAPER, thick=1):
    cv2.putText(a, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def color(x):
    return np.rint(np.clip(x[:, :, ::-1], 0, 1)*255).astype(np.uint8)


def errors(depth, reference):
    """Blue is behind, red is in front. Black invalid reference, gold no hit."""
    hit = np.isfinite(depth) & (depth > 0)
    delta = np.clip(np.where(hit, depth-reference, 0)/.20, -1., 1.)
    value = np.abs(delta)[..., None]
    result = (1-value)*np.array([38., 36., 26.])+value*np.where(
        (delta < 0)[..., None], [60., 68., 245.], [252., 154., 41.])
    result[~hit] = GOLD
    result[reference <= 0] = 0
    return result.astype('uint8')


def transition(q, left, right):
    def good(z):
        return (q.depth > 0) & np.isfinite(z) & (z > 0) & (np.abs(z-q.depth) <= .02)
    a, b = good(left), good(right)
    gray = cv2.cvtColor(color(q.rgb), cv2.COLOR_BGR2GRAY)
    result = np.repeat((gray*.40).astype('uint8')[..., None], 3, axis=2)
    result[~a & b], result[a & ~b] = GREEN, RED
    return result, int((~a & b).sum()), int((a & ~b).sum())


def panel(canvas, x, y, im, title, subtitle):
    canvas[y:y+338, x:x+450] = cv2.resize(im, (450, 338), interpolation=cv2.INTER_AREA)
    text(canvas, title, x, y-11, .55, PAPER, 1)
    text(canvas, subtitle, x, y+360, .47, (184, 197, 202))


def video(a):
    setup()
    root = a.tum/f'rgbd_dataset_freiburg{a.scene}'
    packets, _ = pairs(root)
    truth = poses(root, [t for t, _, _ in packets])
    track = verify_track(packets, read(a.track)) if a.track else None
    anchor, transform = reference_transform(packets, truth, track)
    if anchor and not a.track and 'tracked' in a.name.lower():
        raise ValueError('supply tracked poses for a nonzero display origin')
    engine = Tiled(a.device)
    data = [arrays(SeedMap.load(path)) for path in (a.left, a.right)]
    indices = [i for i in range(len(packets)) if role(i, 40) == 'query']
    a.output.parent.mkdir(exist_ok=True, parents=True)
    if a.gallery:
        a.gallery.mkdir(exist_ok=True, parents=True)
    rows = []
    command = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1440x900',
               '-r', '1', '-i', '-', '-vcodec', 'libx264', '-threads', '1', '-preset', 'fast',
               '-crf', '19', '-pix_fmt', 'yuv420p', '-r', '12', '-movflags', '+faststart', str(a.output)]
    with Popen(command, stdin=PIPE) as writer:
        for j, i in enumerate(indices):
            canvas = np.full((900, 1440, 3), (25, 21, 19), np.uint8)
            text(canvas, 'SplatGain    /    '+a.scene+'    /    '+a.name, 24, 32, .76, GREEN, 2)
            text(canvas, f'HELD VIEW     {i:04d}      {j+1:02d} / {len(indices):02d}', 1100, 31, .58)
            if packets[i][0] not in truth:
                text(canvas, 'Missing reference pose', 60, 410, 1.1, RED)
                rows.append(dict(index=i, status='missing_reference'))
                writer.stdin.write(canvas.tobytes())
                continue
            q = observation(root, packets[i], transform @ truth[packets[i][0]])
            rgb = color(q.rgb)
            outputs, notes, depths = [], [], []
            row = dict(index=i, status='ok')
            for tag, source in zip(('left', 'right'), data):
                field = bounded_field(source, q.K, q.pose, q.size) if a.bounded else source
                img = engine(field, q.K, q.pose, q.size)[0]
                z = img[..., 5]
                metrics = image_scores(z, img[..., :3], q)
                pct = 100*metrics['ok2']/metrics['valid']
                near = 100*metrics['near']/metrics['valid']
                miss = 100*metrics['miss']/metrics['valid']
                outputs.append(color(img[..., :3]))
                depths.append(z)
                notes.append(f'2 cm  {pct:5.1f}%    Near  {near:5.1f}%    Miss  {miss:4.1f}%')
                row.update({tag+'_'+k: metrics[k] for k in ['ok2', 'ok5', 'ok10', 'near', 'miss', 'valid']})
            diff, up, down = transition(q, *depths)
            if up-down != row['right_ok2']-row['left_ok2']:
                raise ArithmeticError('transition count mismatch')
            row.update(repair=up, harm=down)
            rows.append(row)
            panel(canvas, 24, 78, rgb, '01    RGB observation', 'Offline readout   /   640 x 480')
            panel(canvas, 495, 78, outputs[0], '02    '+a.a, notes[0])
            panel(canvas, 966, 78, outputs[1], '03    '+a.b, notes[1])
            panel(canvas, 24, 490, diff, '04    2 cm transitions',
                  f'Repaired  {up:,}  (cyan)    Lost  {down:,}  (red)')
            for n, x in enumerate([495, 966]):
                panel(canvas, x, 490, errors(depths[n], q.depth), f'0{5+n}    Signed depth error  /  '+('A' if n == 0 else 'B'),
                      'Red: near    Blue: far    Gold: miss    Cap: 20 cm')
            text(canvas, 'Complete maps   /   Replay at one held view per second   /   ' +
                 ('Bounded projection' if a.bounded else 'Original projection'), 24, 881, .49, GOLD)
            if a.gallery:
                cv2.imwrite(str(a.gallery/f'{i}.jpg'), np.hstack([rgb, *outputs]),
                            [cv2.IMWRITE_JPEG_QUALITY, 94])
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError('encoding failed')
    save(a.output.with_suffix('.csv'), rows)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for key in ['tum', 'left', 'right', 'output']:
        p.add_argument('--'+key, type=Path, required=True)
    for key in ['scene', 'a', 'b', 'name']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--bounded', action='store_true')
    p.add_argument('--gallery', type=Path)
    p.add_argument('--track', type=Path, help='sealed trace defining the map coordinate system')
    video(p.parse_args())
