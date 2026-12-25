"""Composite: haze, spindrift, breath, flakes, kicked powder, camera blur, glow, grade -> PNG frames"""
import sys; sys.path.insert(0,'src')
import numpy as np, numba as nb, cv2, os, exr, anim as an, rig, breath, hero
SUNC=np.array([1.,.70,.42],np.float32); OW,OH=1920,804
@nb.njit(parallel=True,fastmath=True)
def smoke(Q,lo,h,C,B,f,W,H,z,sd,out,x0,x1,y0,y1):
    n=Q.shape
    for j in nb.prange(y0,y1):
        for i in range(x0,x1):
            u=(i+.5-W/2)/f; v=-(j+.5-H/2)/f; d=np.empty(3)
            for a in range(3): d[a]=B[a,0]*u+B[a,1]*v-B[a,2]
            t0=.05;t1=60.
            for a in range(3):
                q0=(lo[a]-C[a])/d[a];q1=(lo[a]+(n[a]-1)*h-C[a])/d[a]; t0=max(t0,min(q0,q1));t1=min(t1,max(q0,q1))
            if t1<=t0: continue
            st=h*.9; T=1.;Li=0.; t=t0+st*((i*.7548+j*.5698)%1.); zz=z[j,i]
            while t<t1:
                w=min(1.,max(0.,(zz+.012-t)/.02))
                if w<=0: break
                x=(C[0]+d[0]*t-lo[0])/h;y=(C[1]+d[1]*t-lo[1])/h;q=(C[2]+d[2]*t-lo[2])/h; a=int(x);b=int(y);c=int(q)
                if a>=0 and b>=0 and c>=0 and a<n[0]-1 and b<n[1]-1 and c<n[2]-1:
                    fx=x-a;fy=y-b;fz=q-c
                    r=((Q[a,b,c]*(1-fx)+Q[a+1,b,c]*fx)*(1-fy)+(Q[a,b+1,c]*(1-fx)+Q[a+1,b+1,c]*fx)*fy)*(1-fz)+((Q[a,b,c+1]*(1-fx)+Q[a+1,b,c+1]*fx)*(1-fy)+(Q[a,b+1,c+1]*(1-fx)+Q[a+1,b+1,c+1]*fx)*fy)*fz
                    if r>1e-4:
                        # light reaching this point through the plume
                        s=0.
                        for k in range(1,6):
                            a2=int(x+sd[0]*k*4);b2=int(y+sd[1]*k*4);c2=int(q+sd[2]*k*4)
                            if a2>=0 and b2>=0 and c2>=0 and a2<n[0] and b2<n[1] and c2<n[2]: s+=Q[a2,b2,c2]
                        e=np.exp(-r*w*st); Li+=T*(1-e)*np.exp(-s*4*h*.45); T*=e
                t+=st
            out[j,i,0]=1-T; out[j,i,1]=Li
@nb.njit(parallel=True,fastmath=True)
def drift(C,B,f,W,H,z,wx,wy,t,out):
    for j in nb.prange(H):
        for i in range(W):
            zz=z[j,i]
            if zz>420: out[j,i]=0; continue
            u=(i+.5-W/2)/f; v=-(j+.5-H/2)/f; x=C[0]+zz*(B[0,0]*u+B[0,1]*v-B[0,2]); y=C[1]+zz*(B[1,0]*u+B[1,1]*v-B[1,2]); a=x*wx+y*wy-6.5*t; b=-x*wy+y*wx
            n=an.fbm(a/19,b/2.6+.5*an.vn(a/14,b/9,7),200,4)+.45*an.fbm((a-2*t)/60,b/26,210,2); q=min(1.,max(0.,(n-.14)/.50)); out[j,i]=q*q*(3-2*q)*min(1.,zz/28.)*min(1.,(420-zz)/160)
@nb.njit(fastmath=True)
def splat(img,px,py,r,a,dx,dy,z,zz):
    H,W=z.shape
    for q in range(len(px)):
        L=int(max(1,np.hypot(dx[q],dy[q])/max(1.,r[q]*.7)))+1
        for s in range(L):
            cx=px[q]+dx[q]*(s/max(1,L-1)-.5);cy=py[q]+dy[q]*(s/max(1,L-1)-.5);R=r[q];k=int(R*2.2)+1
            for j in range(max(0,int(cy)-k),min(H,int(cy)+k+2)):
                for i in range(max(0,int(cx)-k),min(W,int(cx)+k+2)):
                    if z[j,i]<zz[q]-.02: continue
                    img[j,i]+=a[q]/L*np.exp(-((i+.5-cx)**2+(j+.5-cy)**2)/(R*R))
@nb.njit(parallel=True,fastmath=True)
def mblur(c,z,C0,B0,C1,B1,f0,f1,N,out,V,mv):
    H,W,_=c.shape
    for j in nb.prange(H):
        for i in range(W):
            zz=min(z[j,i],1e5);u=(i+.5-W/2)/f0; v=-(j+.5-H/2)/f0; p=np.empty(3)
            for a in range(3): p[a]=C0[a]+zz*(B0[a,0]*u+B0[a,1]*v-B0[a,2])-C1[a]+V[a]*mv[j,i]
            x=B1[0,0]*p[0]+B1[1,0]*p[1]+B1[2,0]*p[2];y=B1[0,1]*p[0]+B1[1,1]*p[1]+B1[2,1]*p[2];w=-(B1[0,2]*p[0]+B1[1,2]*p[1]+B1[2,2]*p[2])
            dx=(x/w*f1+W/2-.5-i)*.28;dy=(-y/w*f1+H/2-.5-j)*.28; m=np.hypot(dx,dy)
            if m>24: dx*=24/m;dy*=24/m
            for a in range(3):
                s=0.
                for k in range(N):
                    t=(k+.5)/N-.5; X=min(W-1.001,max(0.,i+dx*t));Y=min(H-1.001,max(0.,j+dy*t)); q=int(X);r=int(Y);fx=X-q;fy=Y-r
                    s+=(c[r,q,a]*(1-fx)+c[r,q+1,a]*fx)*(1-fy)+(c[r+1,q,a]*(1-fx)+c[r+1,q+1,a]*fx)*fy
                out[j,i,a]=s/N
def proj(P,C,B,f,W,H): q=(P-C)@B; d=-q[:,2]; d_=np.where(d>.05,d,1e9); return q[:,0]/d_*f+W/2,-q[:,1]/d_*f+H/2,d
_r=np.random.default_rng(4); FL=_r.random((1500,3)); FP=_r.random((1500,4)); HB=_r.uniform(0,62,an.HERD['n'])
_ca={}
def rd(src,f):
    if (src,f) not in _ca:
        if len(_ca)>9: _ca.pop(next(iter(_ca)))
        _ca[src,f]=exr.read(f'{src}/{f:04d}.exr')
    return _ca[src,f]
def farmask(z,k): # 1 where the pixel and its surroundings are distant background
    n=(np.minimum(z,1e5)<14).astype(np.float32); return np.clip(1-3*cv2.GaussianBlur(cv2.dilate(n,np.ones((k,k))),(0,0),k/3),0,1)
def steady(f,src,c,z,R=3):
    H,W=z.shape; sc=W/an.W; C,B,fp,D=an.cam_basis(f)
    if D>5.5: return c
    k=max(3,int(9*sc)|1); m0=farmask(z,k); acc=c.copy(); ws=np.ones((H,W,1),np.float32); K=lambda q:np.array([[q*sc,0,-(W/2-.5)],[0,-q*sc,-(H/2-.5)],[0,0,-1.]])
    for g in range(max(0,f-R),min(an.NF,f+R+1)):
        if g==f or not os.path.exists(f'{src}/{g:04d}.exr'): continue
        c1,z1=rd(src,g); C1,B1,f1,_=an.cam_basis(g); n=np.array([B[0,2],B[1,2],0.]); n/=np.linalg.norm(n)   # vertical plane at the tree line
        G=B1.T@(np.eye(3)+np.outer(C-C1,-n)/330.)@B; M=K(f1)@G@np.linalg.inv(K(fp)); w=cv2.warpPerspective(farmask(z1,k),M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)[...,None]*m0[...,None]
        acc+=cv2.warpPerspective(c1,M,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)*w; ws+=w
    return acc/ws
def comp(f,src,dbg=False):
    c,z=rd(src,f); c=steady(f,src,c,z); H,W=z.shape; sc=W/an.W; C,B,fp,D=an.cam_basis(f); fp*=sc; c=c.copy(); t=f/an.FPS
    zc=cv2.medianBlur(np.minimum(z,1e5),3); I,J=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); ray=np.stack([(I-W/2)/fp,-(J-H/2)/fp,-np.ones_like(I)],-1)@B.T; ray/=np.linalg.norm(ray,axis=-1,keepdims=True); cs=np.clip(ray@an.SUN,-1,1).astype(np.float32); ph=np.clip(cs,0,1)
    # animals travel with the camera: only the world behind them streaks
    mv=np.zeros((H,W),np.float64); k=zc<90; Pw=C+ray[k]*(zc[k]/(-(ray[k]@B[:,2])))[:,None]; mv[k]=np.clip((Pw[:,2]-an.terrain(Pw[:,0],Pw[:,1],0)-.16)/.10,0,1); mv=cv2.dilate(mv,np.ones((3,3))); V=(np.array([*an.path(an.LEAD_S(f+1))[:2],0])-np.array([*an.path(an.LEAD_S(f))[:2],0])).astype(float)
    # spindrift crossing the ground
    d=np.zeros((H,W),np.float32); drift(C,B,fp,W,H,zc.astype(np.float64),.95,.31,t,d); a=(cv2.GaussianBlur(d,(0,0),1.2*sc+.3)*.085*(1-mv)*(zc<300)*float(np.interp(D,[4,14,40],[0.,.5,1.])))[...,None]; c=c*(1-a)+(np.array([.40,.46,.58],np.float32)+SUNC*(.30+.5*ph**8)[...,None])*a
    # herd breath + powder thrown by hooves, as soft splats
    add=np.zeros((H,W),np.float32); Hd=an.HERD; s=an.herd_s(f); near=np.nonzero(np.abs(s-an.LEAD_S(f))<48)[0]; PP=[];RR=[];AA=[]
    if D<75:
        X=an.xf(s[near],Hd['l'][near],Hd['scale'][near],an.SNOW)
        for q,i in enumerate(near):
            m=X[q]@np.r_[1.40,0,1.10,1]
            age=((f+HB[i])%66)/24
            for k in range(7):
                g=age-k*.11
                if 0<g<1.5: PP.append(m[:3]+X[q][:3,0]*(.42*(1-np.exp(-g*3))-.45*g)+[0,0,.10*g+.02*k-.05]); RR.append(.05+.17*g); AA.append(.040*np.exp(-g*1.9)*min(1,g/.12))
        M,T=an.leader(f); legs=[(T,1.,0,f)]+[(X[q],Hd['scale'][i],Hd['off'][i],f) for q,i in enumerate(near) if i<22]
        for li,(T_,sc_,off,_) in enumerate(legs):
            for leg,p0 in rig.PHASE.items():
                p=((f+off)/an.T+p0)%1.; a0=(p-(rig.DUTY-.03))*an.T/an.FPS
                if a0<0: a0+=an.T/an.FPS
                if a0>.75: continue
                rg=np.random.default_rng(int(li*97+ord(leg[1])*13+ord(leg[0])*7+int((f+off)/an.T+p0))); n=46; v=np.c_[rg.normal(.9,.55,n),rg.normal(0,.35,n),rg.gamma(2.,.55,n)]; td=rg.uniform(0,.22,n); g=a0-td; ok=g>0; cx=(.42 if leg[0]=='F' else -.61)-.36; y=.11 if leg[1]=='L' else -.11
                w=np.c_[cx+rg.normal(0,.05,n)+v[:,0]*g*np.exp(-g),y+v[:,1]*g,an.SNOW+.01+v[:,2]*g-3.4*g*g]; ok&=w[:,2]>an.SNOW-.03; w=w[ok]@T_[:3,:3].T/sc_*1.+T_[:3,3]+0*w[ok]; PP+=list(w); RR+=list(rg.uniform(.008,.030,ok.sum())*(1+1.5*g[ok])); AA+=list(rg.uniform(.10,.32,ok.sum())*np.exp(-g[ok]*1.7))
        if PP:
            x,y,dp=proj(np.array(PP),C,B,fp,W,H); r=np.array(RR)*fp/np.maximum(dp,.1); ok=(dp>.5)&(x>-60)&(x<W+60)&(y>-60)&(y<H+60); r1=np.maximum(r,.75); A_=np.array(AA)*(r/r1)**2; o=np.zeros(ok.sum()); splat(add,x[ok],y[ok],r1[ok],A_[ok],o,o,zc,dp[ok]+.05)
        a=(1-np.exp(-add*1.25))[...,None]; c=c*(1-a)+(np.array([.36,.41,.52],np.float32)+SUNC*(.35+1.0*ph**4)[...,None])*a
    # the leader's breath
    Q=breath.load(f)
    if Q is not None:
        lo=breath.origin(float(f)); h=breath.H; cor=np.array([[x,y,k] for x in (0,1) for y in (0,1) for k in (0,1)])*(np.array(breath.N)-1)*h+lo; x,y,dp=proj(cor,C,B,fp,W,H)
        if dp.min()>.1:
            x0,x1=int(np.clip(x.min()-1,0,W)),int(np.clip(x.max()+2,0,W)); y0,y1=int(np.clip(y.min()-1,0,H)),int(np.clip(y.max()+2,0,H)); o=np.zeros((H,W,2),np.float32)
            if x1>x0 and y1>y0: smoke(Q*BK,lo,h,C,B,fp,W,H,cv2.medianBlur(np.minimum(z,1e4),5).astype(np.float64),an.SUN,o,x0,x1,y0,y1); o=cv2.GaussianBlur(o,(0,0),max(.6,.004*fp/D*sc)); c=c*(1-.92*o[...,:1])+np.array([.30,.34,.43],np.float32)*o[...,1:]*1.0+SUNC*(o[...,1:]*(.52+1.35*ph[...,None]**5))
    # catchlight on the near eye, riding on the eyeball and hidden by the blink
    if D<11:
        M,T=an.leader(f); A=T@M[6]; e=(A@np.r_[hero.HO+hero.RH@np.array([.020,-.058,.018]),1])[:3]; vw=C-e; vw/=np.linalg.norm(vw); p=e+.0212*(.97*vw+.20*B[:,1]-.02*B[:,0]); x,y,dp=proj(p[None],C,B,fp,W,H); i0,j0=int(x[0]),int(y[0])
        if 2<i0<W-3 and 2<j0<H-3 and np.median(z[j0-1:j0+2,i0-1:i0+2])>dp[0]-.012:
            R=max(.7,.0014*fp/dp[0]); g=np.exp(-(((I-x[0])/1.25)**2+(J-y[0])**2)/(R*R))*.62*min(1.,.0014*fp/dp[0]/.7)**2*np.clip(1-1.8*(1-abs(f-372)/4.5),0,1 ) if abs(f-372)<4.5 else np.exp(-(((I-x[0])/1.25)**2+(J-y[0])**2)/(R*R))*.62*min(1.,.0014*fp/dp[0]/.7)**2
            g=g[...,None].astype(np.float32); c=c*(1-g)+np.array([.78,.80,.86],np.float32)*g
    # drifting ice crystals / light snowfall in a box that wraps around the camera
    bx=np.array([26.,26.,13.]) if D>9 else np.array([9.,9.,4.5]); v=np.array([1.5,.5,-.45]); sw=.10*np.sin(t*np.array([1.7,2.1,1.3])*(1+FP[:,:1])+FP[:,1:4]*6.28); P=(FL*bx+v*t+sw-C)%bx+C-bx/2; x,y,dp=proj(P,C,B,fp,W,H); C2,B2,fp2,_=an.cam_basis(f+.5); x2,y2,_=proj(P+v*.5/24,C2,B2,fp2*sc,W,H); foc=D if D<30 else 60.; rr=.0019*(.6+FP[:,0])*fp/np.maximum(dp,.2); coc=np.abs(1/np.maximum(dp,.2)-1/foc)*(.0065 if D<30 else .001)*fp; r=np.sqrt(np.maximum(rr,.62*sc)**2+coc**2); ok=(dp>1.15)&(x>-40)&(x<W+40)&(y>-40)&(y<H+40)&(r<26*sc); al=.55*np.minimum(1,(rr/r)**1.35)*(.35+.9*FP[:,2]); g=np.zeros((H,W),np.float32); splat(g,x[ok],y[ok],r[ok],al[ok],np.clip(x2-x,-14,14)[ok],np.clip(y2-y,-14,14)[ok],zc,dp[ok]); g*=1-float(np.interp(D,[5,9],[1,0]))*cv2.GaussianBlur(cv2.dilate((zc<D+1.6).astype(np.float32),np.ones((5,5))),(0,0),2); g=np.clip(g,0,.8)[...,None]; c=c*(1-g)+(np.array([.42,.46,.54],np.float32)+SUNC*(.45+1.3*ph**4)[...,None])*g
    # camera shutter blur, lens glow
    C1,B1,f1,_=an.cam_basis(f+1); o=np.empty_like(c); mblur(c.astype(np.float32),zc.astype(np.float64),C,B,C1,B1,fp,f1*sc,9,o,V,mv); c=o
    b=np.maximum(c-.75,0); gl=sum(w*cv2.GaussianBlur(b,(0,0),s*sc) for w,s in ((.30,4),(.18,14),(.12,46))); c=c+gl+SUNC*(.05*ph**10+.16*ph**60+.004)[...,None]
    # grade
    c=cv2.resize(c,(OW,OH),interpolation=cv2.INTER_CUBIC) if not dbg else c; c=np.maximum(c,0)*np.array([1.045,1.,.93]); y=exr.agx(c,EV+.22*float(np.interp(D,[4,30],[0,1])),1.18,1.16).astype(np.float32); hh,ww=y.shape[:2]; y=np.clip((y-.028)/.972,0,1); y=y+.10*(y*y*(3-2*y)-y); bl=cv2.GaussianBlur(y,(0,0),1.3); y=y+.30*(y-bl)
    I,J=np.meshgrid(np.linspace(-1,1,ww),np.linspace(-1,1,hh)); y*=(1-.20*np.clip((I*I+J*J*.8)/1.8,0,1)**1.3)[...,None]; rg=np.random.default_rng(f); g=cv2.GaussianBlur(rg.normal(0,1,(hh,ww)).astype(np.float32),(0,0),.65)*1.7; l=y.mean(-1); y+=(g*.0062*(1-.5*l))[...,None]
    fd=min(1,(f+1)/12)*min(1,(an.NF-f)/9.); return (np.clip(y*fd,0,1)[...,::-1]*255+rg.random((hh,ww,1))*.99).clip(0,255).astype(np.uint8)
BK=27.; EV=.95
if __name__=='__main__':
    src,dst,fr=sys.argv[1:4]; dbg=len(sys.argv)>4; os.makedirs(dst,exist_ok=True); L=[int(q) for q in fr.split(',')] if ',' in fr or ':' not in fr else range(*[int(q) for q in fr.split(':')])
    for f in L: cv2.imwrite(f'{dst}/{f:04d}.png',comp(f,src,dbg))
