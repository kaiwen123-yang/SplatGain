"""Reproduce and check the ten-page working draft from a local repository checkout."""
import argparse
import hashlib
from pathlib import Path
import re

import pymupdf
import typst
from numbers_from_maps import verify

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STAMP=1798372800


def build(target):
    verify()
    raw=typst.compile(str(HERE/"study.typ"),root=str(HERE),timestamp=STAMP)
    links=set()
    with pymupdf.open(stream=raw,filetype="pdf") as pdf:
        assert len(pdf)==10
        for i,p in enumerate(pdf):
            blocks=p.get_text("blocks")
            body=[s for s in blocks if 42<s[1]<737]
            assert body and max(s[3] for s in body)<739
            assert min(s[0] for s in blocks)>40 and max(s[2] for s in blocks)<p.rect.width-39
            text=p.get_text()
            assert "RESEARCH DRAFT" in text and len(text.split())>350
            assert not any(t in text for t in ("TBD","FIXME","/root/","file://","???"))
            for item in p.get_links():
                uri=item["uri"]
                assert uri.startswith("https://")
                links.add(uri)
                if "/SplatGain/blob/" in uri:
                    key=uri.split("/blob/",1)[1]
                    sha,relative=key.split("/",1)
                    assert re.fullmatch("[0-9a-f]{40}",sha) and (ROOT/relative).is_file(),key
        assert "83.93%" in pdf[0].get_text()
        assert "13.01" in pdf[-1].get_text()
    if target:
        if target.exists():
            assert target.read_bytes()==raw,"refuse to overwrite a different PDF"
        else:
            target.write_bytes(raw)
    print("pages",10,"links",len(links),"bytes",len(raw),"sha256",hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    build(parser.parse_args().output)
