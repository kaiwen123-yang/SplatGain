"""Check the identities, order and weighted losses of all 18 sensor-only fits without torch."""
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from statistics import mean

KINDS=("joint","pose","ray","plain","pool","external")
FIELDS=("loss","original","inner","future","good10","good02","coverage","rgb","entropy",
        "removal","admission","camera_response","ray_response")


def table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(folder):
    previous=folder.parent/"v3ah"
    controls=table(previous/"models.csv")
    inputs=table(folder/"inputs.csv")
    models=table(folder/"models.csv")
    assert len(inputs)==144 and len(models)==18
    assert len({q["code"] for q in models})==1 and len({q["final"] for q in models})==18
    fingerprint=sha256((folder/"inputs.csv").read_bytes()).hexdigest()
    batches={(k,i):[] for k in KINDS for i in range(3)}
    for seed in ("11","29","47"):
        examples=list(csv.DictReader(gzip.open(previous/f"curves/joint_{seed}.csv.gz","rt")))
        header,=[x for x in controls if x["kind"]=="joint" and x["seed"]==seed]
        group=[x for x in models if x["seed"]==seed]
        assert {x["kind"] for x in group}==set(KINDS) and len({x["initial"] for x in group})==1
        for item in group:
            assert int(item["parameters"])==42653202 and item["data"]==fingerprint
            assert int(item["steps"])==len(examples)==432 and item["order"]==header["order"]
            path=folder/f"curves/{item['kind']}_{seed}.csv.gz"
            blob=gzip.decompress(path.read_bytes())
            assert sha256(blob).hexdigest()==item["curve"]
            for i,(q,r) in enumerate(zip(csv.DictReader(io.StringIO(blob.decode())),examples,strict=True),1):
                assert int(q["step"])==i
                assert all(q[k]==r[k] for k in ("scene","example","epoch","temperature"))
                assert abs(float(q["lr"])-float(r["lr"]))<1.e-12
                assert all(math.isfinite(float(q[k])) for k in (*FIELDS,"gradient"))
                assert abs((float(q["inner"])+float(q["future"]))/2-float(q["good10"]))<2.e-7
                expected=float(q["original"])+.20*(1.-float(q["coverage"]))+.05*(1.-float(q["good02"]))
                assert abs(expected-float(q["loss"]))<2.e-7
                batches[item["kind"],int(q["epoch"])].append(q)
    avg=[]
    for (arm,epoch),group in batches.items():
        assert len(group)==432
        avg.append(dict(kind=arm,epoch=epoch+1,count=len(group),
                        **{k:mean(float(q[k]) for q in group) for k in FIELDS}))
    return dict(models=len(models),steps=sum(r["count"] for r in avg),
                touched=sum(int(q["touched"]) for q in inputs),active=sum(int(q["active"]) for q in inputs),
                incidences=sum(int(q["incidences"]) for q in inputs),epochs=avg)


if __name__=="__main__":
    assert __debug__
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"results/v3au"
    print(json.dumps(audit(folder),indent=2,allow_nan=False))
