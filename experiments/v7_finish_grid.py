"""Predefined post-fit optical footprint comparisons on fixed development data."""
STAGE="finish_field"
BASES={"direct":"network_constrained_24","geometric":"geometry_constrained_24","center":"eight_constrained_24",
       "adaptive":"eight_adaptive_24","tight":"tight_adaptive_24","near":"tight_constrained_24",
       "extended":"tight_adaptive_48","filled":"filled_constrained_24","short":"tight_adaptive_6"}
ACTIONS=("source","area","two","half","same","four","local")
ARMS=("protected","candidate","network",*(a+"__"+k for a in BASES for k in ACTIONS))
