"""Matched pre- and post-commit estimates for the same encoded optical change."""
STAGE="withdrawal"
ORIGINS=("gain","coverage","coupled")
TESTS=("before","after","paired","dual","conservative","cover","soft","raise_only","reduce_only",
       "dual_raise","selective","openings","light","shuffled","barrier","sensed","raw")
ARMS=("protected","candidate","network",*(k+"_"+s for k in ORIGINS for s in ("source","target",*TESTS)))
