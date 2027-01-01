"""Build a private copy of the optical adjoint with explicit negative-depth veto."""
import os
import subprocess
from experiments.v10_protocol import CODE, run_root, record, digest


def initialize(root):
    source=CODE/"src/splatgain/native/v8_adjoint.cu"
    phrase="mass *= d >= .3f ?"
    body=source.read_text()
    assert body.count(phrase)==1
    custom=body.replace(phrase,"mass *= d < 0.f ? 0.f : d >= .3f ?")
    src=root/"visible.cu"
    dest=root/"visible.so"
    assert not src.exists() and not dest.exists()
    src.write_text(custom)
    subprocess.run(["nvcc","-DSG_PER_CAMERA","-arch=sm_120","-std=c++17","-O3","-shared",
                    "-Xcompiler","-fPIC",str(src),"-o",str(dest)],check=True)
    lock=dict(kernel=digest(dest),adjoint=digest(source),compiled=digest(src))
    for key,expression in (("commit","HEAD"),("tree","HEAD^{tree}")):
        lock[key]=subprocess.check_output(["git","rev-parse",expression],text=True).strip()
    record(root/"revision.json",lock)
    print("pinned",lock["commit"],flush=True)


if __name__=="__main__":
    os.umask(0o077)
    initialize(run_root())
