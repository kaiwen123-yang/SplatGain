"""Offline controls. Two fitted inputs are each counted as 288 full optimization steps."""
POLICIES=("half","open","local","broad","twice","exclusive","graded","learned","checked","shuffled")
TINT=("half","open","local","learned")
ARMS=("protected","candidate","rgbd","strict","left","right",
       *(a+"_"+t for a in POLICIES for t in ("linear","thick","area")),
       *(a+"_tint"for a in TINT))
STAGE="contour_field"
