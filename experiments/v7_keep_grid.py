"""Shared start and actual quantized endpoint. Shift the weights within old and new slots separately."""
STAGE="keep_field"
BASES=("near","tight","extended","filled")
OPTIONS=("end","appearance","half","measured","guard","shared","strict","roll","lock","fixed")
ARMS=("protected","candidate","network",*(k+"__"+a for k in BASES for a in OPTIONS))
