#!/bin/bash
# composite every frame in four parallel chunks, then encode with sound
cd "$(dirname "$0")/.."; mkdir -p out/png; n=$(ls out/final | grep -c '[0-9]\.exr$'); [ "$n" -eq 432 ] || { echo "only $n frames rendered"; exit 1; }
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for r in 0:108 108:216 216:324 324:432; do python3 src/post.py out/final out/png $r & done; wait
[ "$(ls out/png/*.png | wc -l)" -eq 432 ] || { echo "composite incomplete"; exit 1; }
python3 src/audio.py
ffmpeg -y -loglevel error -framerate 24 -i out/png/%04d.png -i out/audio.wav -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -vf "scale=out_color_matrix=bt709:out_range=tv" -c:a aac -b:a 192k -shortest -movflags +faststart videos/caribou_migration.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of compact videos/caribou_migration.mp4; ls -la videos/caribou_migration.mp4
