"""Paired, frozen forward interventions. The final solver always gets the original measurements."""
INPUT=("real","mixed")
FRAMES=(1,4,7,10,13,16)
MODEL=("K","L")
CASES={"joint":("live","mute","move","camera","previous","insert","uniform","tracks","final","physical"),
       "pooled":("live","mute","move","tracks"),"outer":("live","final")}
