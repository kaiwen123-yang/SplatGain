"""Run the same frozen section reader with two new, separate collections of sealed maps."""
import os
import sys
from unittest.mock import patch
from experiments import v7_footprint as reader
from experiments.v7_section_check import SETTINGS


if __name__=="__main__":
    os.umask(0o077)
    stage=sys.argv[1]
    design=SETTINGS[stage]
    if len(sys.argv)>2:
        s=sys.argv[2]
        assert s in reader.SCENES
        with patch.multiple(reader,STAGE=stage,DESIGN=design):
            reader.examine(s)
    else:
        for name in design:
            reader.verify_group(reader.ROOT,"assay_"+name,4)
        tasks={s:(set(),"v7_section_replay",[stage,s],[f"results/{stage}_{r}_{s}.csv"for r in reader.TOTAL])
               for s in reader.SCENES}
        reader.run(stage,tasks,2)
        for r,n in reader.TOTAL.items():
            rows=[v for s in reader.SCENES for v in reader.read(reader.ROOT/f"results/{stage}_{r}_{s}.csv")]
            assert len(rows)==n
            reader.emit.save(f"{stage}_{r}",rows)
