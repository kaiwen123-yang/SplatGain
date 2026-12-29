"""Frozen before scoring. The aperture source always names a previously delivered shape."""
STAGE="deposit_field"
BASES=("network","network_joint8","network_joint8_boost","candidate_joint8","strict")
METHODS=("joint","minimum","fixed","rotate","broad","free","relaxed","front","rear","flat",
         "outside","border","hole")
ARMS=("protected",*BASES,*(name+"__"+k for name in BASES for k in (*METHODS,"tint","empty")))
