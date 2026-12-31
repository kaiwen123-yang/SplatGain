"""Build a fixed-date research draft and check layout, links and pinned evidence."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPO = "https://github.com/kaiwen123-yang/SplatGain/"
STAMP = 1798732800
HEADINGS = ("Camera and surface competition", "What a conflicting ray", "Which observations",
            "Throughput and quality", "What improved", "A centre hit", "Does attention",
            "Transferring the update", "Resource limits", "What remains after protecting",
            "Does the result survive", "Six recordings", "What survives in map", "When should a new",
            "Which pose gains survive",
            "What does directional colour cost",
            "Equal resolution changes",
            "Colour can be observed",
            "Can a better choice recover",
            "Editing an oriented footprint",
            "A signed response inside",
            "What survives after the network writes",
            "Can the network reach",
            "Refitting colour on",
            "How much time can overlap",
            "Which part of a thin surface",
            "Two exposures, one shared",
            "Discrete camera and foreground",
            "An old foreground can be",
            "A new office reverses",
            "The same view can pass",
            "Can we trim just the unsupported",
            "When the optical order",
            "When can a message change",
            "What if the program receives",
            "Do the camera gains survive",
            "Which resource tests pass",
            "What the experiments establish")


BRIEF = ("Which RGB-D Gaussian Map Updates", "Competing explanations", "From raw input",
         "Testing the same map", "Camera, surface and structure", "Implications for robotic mapping")


def validate(raw,brief=False):
    import pymupdf
    doc = pymupdf.open(stream=raw,filetype="pdf")
    headings = BRIEF if brief else HEADINGS
    assert len(doc)==len(headings)==(6 if brief else 38)
    links=set()
    for i,(page,heading) in enumerate(zip(doc,headings,strict=True),1):
        text = " ".join(page.get_text().split())
        prefix = "SPLATGAIN ROBOTIC MAPPING WORKING PAPER" if brief else "SPLATGAIN RGB-D GAUSSIAN MAPPING RESEARCH DRAFT"
        ending = "Research draft · " if brief else "Methods and experimental evidence "
        assert text.startswith(prefix), (i,text[:100])
        assert heading in text and text.endswith(ending+str(i)), (i,text[:110],text[-75:])
        assert len(text.split())>=300 and not any(c in text for c in ("\ufffd","□","%%EVIDENCE%%"))
        assert abs(page.rect.width-612)<.1 and abs(page.rect.height-792)<.1
        blocks = page.get_text("blocks")
        assert all(42 < b[0] < b[2] < 574 and 16 < b[1] < b[3] < 778 for b in blocks), i
        body = [b for b in blocks if 41 < b[1] < 708]
        assert body and max(b[3]for b in body)<708, (i,max(b[3]for b in body))
        targets = [e.get("uri","")for e in page.get_links()]
        assert len(targets)>=3 and all(t.startswith("https://")for t in targets)
        links.update(targets)
        print("page",i,"words",len(text.split()),"links",len(targets),"body to",round(max(v[3]for v in body),2))
    frame, = re.findall(r'#let frame = "([0-9a-f]{40})"',(HERE/"design.typ").read_text(encoding="utf8"))
    targets = [unquote(t.split("/blob/"+frame+"/",1)[1].split("#")[0])for t in links if t.startswith(REPO+"blob/"+frame+"/")]
    assert len(targets)>=(17 if brief else 22) and len([t for t in links if "arxiv.org/abs/" in t])>=11
    assert all("/blob/"not in t or "/blob/"+frame+"/" in t for t in links)
    for rel in targets:
        stored = subprocess.check_output(["git","show",frame+":"+rel],cwd=ROOT)
        assert stored,rel
        if rel.startswith("results/"):
            work = (ROOT/rel).read_bytes()
            assert stored.replace(b"\r\n",b"\n")==work.replace(b"\r\n",b"\n"),rel
    print("verified source links",len(targets),"all distinct URLs",len(links),"frame",frame)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--verify",type=Path)
    p.add_argument("--brief",action="store_true",help="build the six-page research paper")
    a = p.parse_args()
    if a.verify and a.output:
        p.error("choose building or verification")
    subprocess.run([sys.executable,"-B",str(HERE/"facts.py")],check=True,cwd=ROOT)
    if a.verify:
        raw = a.verify.read_bytes()
    else:
        import typst
        subprocess.run([sys.executable,"-B",str(HERE/"charts.py"),"--check"],check=True,cwd=ROOT)
        source = HERE/("brief.typ" if a.brief else "manuscript.typ")
        raw = typst.compile(str(source),root=str(ROOT),timestamp=STAMP)
    validate(raw,a.brief)
    print("PDF",len(raw),"sha256",sha256(raw).hexdigest())
    if a.output:
        if a.output.exists():
            if a.output.read_bytes()!=raw:
                raise FileExistsError("refusing to replace a different draft")
        else:
            with a.output.open("xb")as f:
                f.write(raw)


if __name__=="__main__":
    main()
