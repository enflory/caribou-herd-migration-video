#!/bin/bash
cd "$(dirname "$0")/.."; export OMP_NUM_THREADS=1
for r in 0:108 108:216 216:324 324:432; do python3 src/card.py out/card $r & done; wait
n=$(ls out/card/*.png | wc -l); [ "$n" -eq 432 ] || { echo "only $n frames"; exit 1; }
ffmpeg -y -loglevel error -framerate 24 -i out/card/%04d.png -i videos/caribou_migration.mp4 -map 0:v -map 1:a -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -vf "scale=out_color_matrix=bt709:out_range=tv" -c:a copy -movflags +faststart videos/caribou_christmas_card.mp4 && ls -la videos/caribou_christmas_card.mp4 && echo card-done
