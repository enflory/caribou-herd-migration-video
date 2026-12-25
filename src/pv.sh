cd "$(dirname "$0")/.."; python3 src/post.py out/t out/tp $1,$2 dbg & python3 src/post.py out/t out/tp $3,$4 dbg & wait
python3 -c "
import cv2,numpy as np
g=[cv2.imread(f'out/tp/{f:04d}.png') for f in ($1,$2,$3,$4)];cv2.imwrite('out/v.png',np.vstack([np.hstack(g[:2]),np.hstack(g[2:])]))"
