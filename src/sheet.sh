#!/bin/bash
cd "$(dirname "$0")/.."
python3 src/prev.py side face >/dev/null 2>&1 & python3 src/prev.py q prof >/dev/null 2>&1 & wait
python3 -c "
import cv2,numpy as np
g=lambda n,h=560:(lambda i:cv2.resize(i,(int(i.shape[1]*h/i.shape[0]),h)))(cv2.imread(f'out/prev_{n}.png'))
a=np.hstack([g('side'),g('q')]);b=np.hstack([g('face'),g('prof')]);w=min(a.shape[1],b.shape[1]);cv2.imwrite('out/prev.png',np.vstack([a[:,:w],b[:,:w]]))"
