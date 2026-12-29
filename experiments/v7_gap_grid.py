"""For each delivered input, compare four analytic optical constraints with same-volume controls."""
STAGE="gap_field"
BASES=("network_joint8","network_joint8_boost","candidate_joint8","strict")
OPTIONS=("empty","joint","tight","adaptive","wide","zero","tight_roll","wide_roll","wide_tint")
ARMS=("protected","candidate",*(a+"__"+m for a in BASES for m in OPTIONS))
