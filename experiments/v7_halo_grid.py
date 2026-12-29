"""Fixed-position removal of independent flank selection, with and without model-based proposals."""
STAGE="halo_field"
CASES=("masked","adjacent","full","geometric","colour","steady","bright","flat","spread","flex","seven","wide","shift")
GUARD=("masked","adjacent","full","colour","flex")
EXPAND=("full","flex","colour")
ARMS=("protected","candidate",*CASES,*(a+"_guard" for a in GUARD),
      *(a+"_"+k for a in EXPAND for k in ("gain","growth","coverage","vacant")))
