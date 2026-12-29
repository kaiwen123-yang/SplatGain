"""Development grid. Never used on the held split."""
from typing import NamedTuple


class Plan(NamedTuple):
    at: str
    law: str
    radius:int=3
    keep:float=1.
    segment:str="all"


DESIGNS={
    "middle":Plan("half","double"),
    "nearest":Plan("half","nearest"),
    "dense":Plan("half","dense"),
    "sides":Plan("half","sides"),
    "rgb":Plan("half","color"),
    "strict":Plan("half","strict"),
    "seven":Plan("half","double",7),
    "bare":Plan("half","double",keep=0.),
    "guard":Plan("half","double",keep=8.),
    "old":Plan("half","double",segment="old"),
    "added":Plan("half","double",segment="added"),
    "observed":Plan("raw","raw"),
    "leave":Plan("omit","double"),
    "quarter":Plan("quarter","double"),
    "three":Plan("three","double"),
    "multi":Plan("multi","double"),
    "dual":Plan("dual","double"),
}
ARMS=("protected","candidate",*(name+"_"+str(j)for name in DESIGNS for j in (16,64)))
STAGE="virtual_map"
INNER="virtual_inner"
