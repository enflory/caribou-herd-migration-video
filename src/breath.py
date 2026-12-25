"""Exhaled vapour: one incompressible 3D smoke simulation per breath, in a box travelling with the muzzle."""
import sys; sys.path.insert(0,'src')
import numpy as np, numba as nb, scipy.fft as sf, os, anim as an, hero, zlib
H=.0092; N=(180,120,112); LO=np.array([-.92,-.55,-.52]); STARTS=[150,212,272,330,387]; WIND=np.array([.62,.16,.0]); SUB=2; DT=1/(an.FPS*SUB)
def nose(f):
    M,T=an.leader(f); A=T@M[6]; P=[];D=[]
    for s in (1,-1): P.append((A@np.r_[hero.HO+hero.RH@np.array([.276,s*.034,-.013]),1])[:3]); d=A[:3,:3]@hero.RH@np.array([.93,s*.27,.10]); D.append(d/np.linalg.norm(d))
    return np.array(P),np.array(D)
_nx=np.array([nose(f)[0].mean(0) for f in range(140,an.NF+2)]); from scipy.ndimage import gaussian_filter1d as gf
_ns=gf(_nx,9,axis=0,mode='nearest')
def origin(f):
    # past the ends extend linearly so box velocity stays constant
    q=f-140; i=int(np.clip(np.floor(q),0,len(_ns)-14)); return _ns[i]+(q-i)*(_ns[i+1]-_ns[i])+LO
@nb.njit(parallel=True,fastmath=True)
def advect(F,U,amb,dt):
    n0,n1,n2,c=F.shape; O=np.zeros_like(F); k=dt/H
    for i in nb.prange(n0):
        for j in range(n1):
            for l in range(n2):
                x=i-k*(U[i,j,l,0]+amb[0]);y=j-k*(U[i,j,l,1]+amb[1]);z=l-k*(U[i,j,l,2]+amb[2])
                if x<0 or y<0 or z<0 or x>=n0-1.001 or y>=n1-1.001 or z>=n2-1.001: continue
                a=int(x);b=int(y);d=int(z);u=x-a;v=y-b;w=z-d
                for m in range(c):
                    O[i,j,l,m]=((F[a,b,d,m]*(1-u)+F[a+1,b,d,m]*u)*(1-v)+(F[a,b+1,d,m]*(1-u)+F[a+1,b+1,d,m]*u)*v)*(1-w)+((F[a,b,d+1,m]*(1-u)+F[a+1,b,d+1,m]*u)*(1-v)+(F[a,b+1,d+1,m]*(1-u)+F[a+1,b+1,d+1,m]*u)*v)*w
    return O
def mac(Q,U,amb,dt):
    a=advect(Q,U,amb,dt); b=advect(a,-U,-amb,dt); c=a+.5*(Q-b); return np.where((c<0)|(np.abs(c-a)>.6*a+.004),a,c)
def run(b):
    st=STARTS[b]; end=min(an.NF,st+84); U=np.zeros((*N,3),np.float32); Q=np.zeros((*N,2),np.float32)   # density, warmth
    G=np.stack(np.meshgrid(*[np.arange(n)*H for n in N],indexing='ij'),-1).astype(np.float32); kx=[sf.fftfreq(n)*2*np.pi for n in N[:2]]+[sf.rfftfreq(N[2])*2*np.pi]; K=np.stack(np.meshgrid(*kx,indexing='ij'),-1).astype(np.float32); K2=(K**2).sum(-1);K2[0,0,0]=1; vis=np.exp(-K2*.0015)
    e=np.minimum.reduce([np.minimum(np.arange(n),n-1-np.arange(n)).reshape([-1 if i==a else 1 for i in range(3)])*np.ones(N) for a,n in enumerate(N)]); edge=np.clip(e/7,0,1)[...,None].astype(np.float32)
    wob=np.zeros((2,3)); r=np.random.default_rng(b); os.makedirs('out/br',exist_ok=True); L=26.
    for f in range(st,end):
        for q in range(SUB):
            t=f+q/SUB; O=origin(t); amb=(WIND-(origin(t+.5)-origin(t-.5))*an.FPS).astype(np.float32); p=(t-st)/L
            a=np.sin(np.pi*min(1,p)**.62)**1.1 if p<1 else 0.
            if a>0:
                P,D=nose(t)
                for s in range(2):
                    d=G-(P[s]+D[s]*.012-O).astype(np.float32); w=np.exp(-(d**2).sum(-1)/(2*.0135**2)); wob[s]=.80*wob[s]+r.normal(0,.20,3); jit=D[s]+wob[s]; U+=(w[...,None]*np.minimum(1,1.4*a))*(jit*2.9*a*(1+.35*np.sin(t*2.1+s))-U); Q[...,0]+=w*a*DT*26; Q[...,1]+=w*a*DT*26
            U[...,2]+=DT*Q[...,1]*.95
            # vorticity confinement keeps the small curls alive
            g=lambda A,ax:np.gradient(A,axis=ax); wx=g(U[...,2],1)-g(U[...,1],2); wy=g(U[...,0],2)-g(U[...,2],0); wz=g(U[...,1],0)-g(U[...,0],1); m=np.sqrt(wx*wx+wy*wy+wz*wz); gx,gy,gz=np.gradient(m); l=np.sqrt(gx*gx+gy*gy+gz*gz)+1e-5; gx/=l;gy/=l;gz/=l; E=.42
            U[...,0]+=E*(gy*wz-gz*wy);U[...,1]+=E*(gz*wx-gx*wz);U[...,2]+=E*(gx*wy-gy*wx)
            Fh=sf.rfftn(U*edge,axes=(0,1,2),workers=1); dv=(K*Fh).sum(-1)/K2; Fh=(Fh-K*dv[...,None])*vis[...,None]; U=sf.irfftn(Fh,s=N,axes=(0,1,2),workers=1).astype(np.float32)
            U,Q=advect(U,U,amb,DT)*.996,mac(Q,U,amb,DT)*edge; age=max(0,(t-st)/an.FPS); Q[...,0]*=np.exp(-DT*(.30+.50*max(0,age-1.25))); Q[...,0]=np.maximum(0,Q[...,0]-DT*.016); Q[...,1]*=np.exp(-DT*1.6)
        q8=np.clip(Q[...,0]*60,0,65535).astype(np.uint16); open(f'out/br/{b}_{f:04d}.z','wb').write(zlib.compress(q8.tobytes(),1))
    print('breath',b,st,end,'max density',Q[...,0].max(),flush=True)
def load(f):
    o=None
    for b in range(len(STARTS)):
        p=f'out/br/{b}_{f:04d}.z'
        if os.path.exists(p): d=np.frombuffer(zlib.decompress(open(p,'rb').read()),np.uint16).reshape(N).astype(np.float32)/60; o=d if o is None else o+d
    return o
if __name__=='__main__': nb.set_num_threads(1); run(int(sys.argv[1]))
