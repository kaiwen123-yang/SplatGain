"""Single- versus double-endpoint controls; descriptor names never specify the evaluation split."""
STAGE="moment_field"
SOURCES=("strict","rgbd","candidate","network")
GATES=("every","twice","learned")
ACTIONS=("duplicate","area","two")
ARMS=("protected",*SOURCES,
      *(k+"_"+a+"_"+method for k in SOURCES for a in GATES for method in ACTIONS),
      *(k+"_"+name for k in SOURCES for name in ("four","peak","outer","small")),
      "merge_all","merge_twice","merge_learned")
