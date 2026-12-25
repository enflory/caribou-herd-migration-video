#!/bin/bash
# two workers share one frame list: every 16th frame first, then the gaps
cd "$(dirname "$0")/.."; mkdir -p out/final; find out/final -name '*.lock' -delete
L=$(python3 -c "
o=[];s=set()
for st in (16,8,4,2,1):
    for f in list(range(0,432,st))+[431]:
        if f not in s: s.add(f);o.append(f)
print(','.join(map(str,o)))")
for w in 1 2; do python3 src/scene.py 1 8 2 out/final $L lock > out/final_$w.log 2>&1 & done; wait; echo "render exit; frames: $(ls out/final/*.exr | wc -l)"
