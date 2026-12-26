"""Run a project module with the installed gsplat and CUDA stack."""
import runpy
import sys

if __name__=="__main__":
    name = sys.argv.pop(1)
    if not name.startswith(("experiments.v3","splatgain.v3")):
        raise ValueError("expected a project module")
    runpy.run_module(name,run_name="__main__",alter_sys=True)
