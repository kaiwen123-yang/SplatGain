"""Matched short adjustment schedules and controls. Retain all checkpoints."""
STAGE="supported_field"
SOURCES={"candidate":("sculpt_field","candidate"),"network":("sculpt_field","network"),
         "four":("sculpt_field","network_joint4"),"eight":("sculpt_field","network_joint8"),
         "moment":("sculpt_field","network_joint8_boost"),"filled":("gap_field","network_joint8_boost__joint"),
         "tight":("gap_field","network_joint8_boost__tight"),"geometry":("sculpt_field","candidate_joint8")}
STEPS=(6,12,24,48)
TREATMENTS={k:(("strict","constrained","adaptive","rgbd")if k in ("network","eight","tight")else
               ("strict","constrained")if k in ("candidate","filled","geometry")else ("constrained",))for k in SOURCES}
ARMS=("protected",*SOURCES,*(f"{name}_{a}_{step}"for name,ops in TREATMENTS.items()for a in ops for step in STEPS))
