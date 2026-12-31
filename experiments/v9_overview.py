"""Read the original v8 ledger plus explicitly verified v9 recoveries."""
import os
from pathlib import Path
from experiments import v8_overview as history


def check_recovery(root):
    path=root/"receipts"
    before=path/"v9_trim_boundary.exit"
    restored=path/"v9_trim_edges.exit"
    if before.exists()and restored.exists()and restored.read_text().strip()=="0":
        assert before.read_text().strip()=="1" and not (path/"v9_trim_boundary.json").exists()
        assert "ImportError: cannot import name 'LAYER' from 'experiments.v9_trim'"in (
            root/"log/v9_trim_boundary.out").read_text()
        record=history.load(path/"v9_trim_edges.json")
        assert set(record["done"])=={"lap1","lap3"}and not record["failed"]
        history.RESUMED["v9_trim_boundary"]="v9_trim_edges"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_recovery(Path(os.environ["SG_RUN"]))
    history.main()
