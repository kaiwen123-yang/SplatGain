"""On-demand reconstruction of a derived input. A completed field only needs the original receipt."""
import fcntl
from pathlib import Path
import os
from experiments.v3t_ledger import restore


def require_ledger(n):
    if n not in (1,2,3):
        raise ValueError("invalid lap")
    root = Path(os.environ["BASE"])
    locks = root/"log"
    locks.mkdir(exist_ok=True)
    with (locks/f"restore-ledger-{n}.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        restore(n)
    return root/f"boards/{n}/input/ledger"
