"""Matched moves on three sources. No choice uses test views."""
STAGE="sculpt_field"
BASES=("candidate","network","strict")
ONE=("joint","peak","shape","centre","geometry","centred","reverse","shuffle","free","permissive","observed")
CHAIN=("joint2","joint4","joint8","peak8","geometry8","observed8","joint8_boost","joint8_small")
ARMS=("protected",*BASES,*(name+"_"+m for name in BASES for m in (*ONE,*CHAIN)))
