import sys;sys.path.insert(0,'src')
import exr,numpy as np,cv2,glob
o=sys.argv[1]; L=[]
for p in sys.argv[2:]: c,z=exr.read(p); L.append((exr.agx(c,1.0)[...,::-1]*255).astype(np.uint8)); print(p,'z',np.percentile(z,[1,50,99]).round(1),'mean',c.mean((0,1)).round(3))
if len(L)==4: L=[np.hstack(L[:2]),np.hstack(L[2:])]
cv2.imwrite(o,np.vstack(L))
