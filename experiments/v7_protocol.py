"""Locked object split and intervention definitions. This module cannot access a sensor or a query."""
from dataclasses import dataclass

ORDER=("G","H","I")
SEEDS=(11,29,47)
PLACE=("cubicle_frame","kitchen_mantis","office_ship","outdoor_mouse")
HELD=("hallway_bluecable","hallway_pottedplant","hallway_trex","meetingroom_wires","meetingroom_robot",
      "meetingroom_butterfly","lobby_rabbit","lobby_horse","stairs_wasp","stairs_woodenstand","stairs_loadertruck")
ABSENT="lobby_pterodactyl"
CORE=("joint","pooled","outer","both")
ACTORS={"G":(*CORE,"independent","disordered","local"),
        "H":(*CORE,"features","noexchange","local"),
        "I":(*CORE,"detached","untaught","local")}
ROOT_ARMS=("protected","candidate","analytic","analytic_direction")
EXTERNAL=("go160","go640")


@dataclass(frozen=True)
class Trial:
    name:str
    forward:str="live"
    update:str="live"
    direction:bool|str=True
    occupancy:str="landmark"
    calibration:bool=True
    tint:bool=True
    supplement:str=""

    def options(self):
        return dict(variant=self.update,directional=self.direction,mode=self.occupancy,
                    adaptive=self.calibration,tint=self.tint)


PLAIN=Trial("same",update="legacy",direction=False,occupancy="none",calibration=False)
PRIMARY=Trial("primary")
OPEN=Trial("open",occupancy="none")
CENTER=Trial("center",direction="centered")
FOUR=Trial("stereo",supplement="gated")
EXTRA=(Trial("norigid",update="norigid"),Trial("noold",update="noold"),
       Trial("nonew",update="nonew"),Trial("mute",forward="mute"),
       Trial("novote",forward="novote"),Trial("permute",forward="permute"),
       Trial("noexchange",forward="nocross"),Trial("noarm",update="legacy"),
       Trial("noaxis",direction=False),Trial("nocalibration",calibration=False))


def policies(family,kind):
    assert kind in ACTORS[family]
    base=(PLAIN,PRIMARY)
    if kind=="joint":
        base=(*base,OPEN,CENTER)
    if family in ("H","I")and kind in (*CORE,"local"):
        base=(*base,FOUR)
    if family=="I"and kind=="joint":
        base=(*base,*EXTRA)
    return base


def stages():
    yield "anchor",ROOT_ARMS
    for family in ORDER:
        for j in SEEDS:
            yield f"{family}_{j}",tuple(f"{family}_{j}_{k}_{a.name}"
                     for k in ACTORS[family]for a in policies(family,k))


def arms(external=True):
    return tuple(x for stage,items in stages()for x in items)+(EXTERNAL if external else ())


if __name__=="__main__":
    names=arms()
    assert len(names)==len(set(names))
    print("maps per object",len(names),"delivered split",len(HELD)*len(names),"views",6*len(HELD)*len(names))
    for name,group in stages():
        print(name,len(group))
