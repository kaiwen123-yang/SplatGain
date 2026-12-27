"""Versions sharing the V3AU transformer, all input writes and the same ray operator."""
ORDER=("prepared","go","packed","five","resident_hot","paged","compact","overlap","three",
       "old","replace","four")
PROGRAMS=tuple(a for a in ORDER if a not in ("go","compact"))
PACKED=("packed","prepared","replace","five","four","three")
WARM=("prepared","resident_hot","replace","five","four","three")
PROFILE={"replace":"replace","five":"five","four":"four","three":"three"}
CONFIG={a:("au4",a!="old",a in PACKED or a=="paged",PROFILE.get(a,"full")) for a in PROGRAMS}
