"""Assemble the visual evidence for the report from the validated public RGB-D comparison film."""
from pathlib import Path
from hashlib import sha256
import csv
import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT/"results/v3y"
DEST = PROJECT/"docs/study"
NAMES = ("original_pct","go_pct","ddd_pct","analytic_pct","learned_pct")


def assemble():
    manifest, = csv.DictReader((SOURCE/"film.csv").open(encoding="utf8"))
    movie = SOURCE/"comparison.mp4"
    assert sha256(movie.read_bytes()).hexdigest()==manifest["sha"]
    capture = cv2.VideoCapture(str(movie))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT))==2028
    cases = list(csv.DictReader((SOURCE/"film_focus.csv").open(encoding="utf8")))
    footage,records = [],[]
    # Two developmental counterexamples and one training-source diagnostic.
    for n in (2,3,4):
        r = cases[n]
        image_id = (117+5*n+2)*12
        capture.set(cv2.CAP_PROP_POS_FRAMES,image_id)
        ok,image = capture.read()
        assert ok and image.shape==(900,1600,3)
        cells = []
        for k in (0,1,2,3,4,6):
            x,y = 32+(k%4)*388,140+(k//4)*342
            crop = image[y:y+276,x:x+368]
            assert crop.shape==(276,368,3) and crop.std()>2.
            cells.append(crop)
        footage.append(np.hstack(cells))
        records.append(dict(scene=r["scene"],pair=r["index"],movie_frame=image_id,split=r["split"],
                       **{k:r[k] for k in NAMES}))
    capture.release()
    destination = DEST/"examples.jpg"
    assert cv2.imwrite(str(destination),np.vstack(footage),[cv2.IMWRITE_JPEG_QUALITY,93])
    with (DEST/"examples.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(destination.name,destination.stat().st_size)


if __name__=="__main__":
    cv2.setNumThreads(1)
    assemble()
