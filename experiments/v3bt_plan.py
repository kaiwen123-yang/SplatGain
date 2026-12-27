"""Fixed schedule for paired native delivery under two fast camera estimates."""
REGIMES=("direct","symmetric")
ORDER=("prepared","go","pool","four","compact","plain","packed","mute","replace","five")
CONFIG={"prepared":("au4",True,True,"full"),"packed":("au4",True,True,"full"),
        "pool":("pool4",True,True,"full"),"plain":("plain4",True,True,"full"),
        "mute":("mute4",True,True,"full"),"four":("au4",True,True,"four"),
        "five":("au4",True,True,"five"),"replace":("au4",True,True,"replace")}
assert set(CONFIG)==set(ORDER)-{"go","compact"}
THREADS=20
