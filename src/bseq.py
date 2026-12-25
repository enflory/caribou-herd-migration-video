import sys;sys.path.insert(0,'src')
import breath,post,exr,numpy as np,cv2,anim as an,glob
fs=[388,392,396,400,405,410,416,422]; c0,z=exr.read('out/f/0404.exr'); C,B,fp,D=an.cam_basis(404); H,W=z.shape; I,J=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); ray=np.stack([(I-W/2)/fp,-(J-H/2)/fp,-np.ones_like(I)],-1)@B.T; ray/=np.linalg.norm(ray,axis=-1,keepdims=True); ph=np.clip(ray@an.SUN,0,1); L=[]
for f in fs:
    Q=breath.load(f); c=c0.copy()
    if Q is not None:
        o=np.zeros((H,W,2),np.float32); lo=breath.origin(404.)+0; post.smoke(Q*post.BK,lo,breath.H,C,B,fp,W,H,cv2.medianBlur(np.minimum(z,1e4),5).astype(np.float64),an.SUN,o,0,W,0,H); c=c*(1-.92*o[...,:1])+np.array([.27,.31,.40],np.float32)*o[...,1:]+post.SUNC*(o[...,1:]*(.42+1.15*ph[...,None]**5))
    L.append(cv2.resize((exr.agx(c,.95,1.16,1.1)[...,::-1]*255).astype(np.uint8)[80:,300:],(490,228),interpolation=cv2.INTER_AREA))
cv2.imwrite('out/bseq.png',np.vstack([np.hstack(L[i:i+2]) for i in range(0,8,2)]))
