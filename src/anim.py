"""Everything that moves, as pure functions of frame number. Shared by the renderer and the compositor."""
import numpy as np, numba as nb, rig
from scipy.interpolate import PchipInterpolator as PI
FPS=24; NF=432; W,Ht=1280,536; T=rig.T_CYC; V0=rig.V0
# ---------- noise / terrain
@nb.njit(fastmath=True)
def _h(i,j,s): n=(i*374761393+j*668265263+s*974634777)&0x7fffffff; n=((n^(n>>13))*1274126177)&0x7fffffff; return ((n^(n>>16))&0xffff)/65535.
@nb.njit(fastmath=True)
def _g(i,j,s,u,v): t=_h(i,j,s)*6.2831853; return np.cos(t)*u+np.sin(t)*v
@nb.njit(fastmath=True)
def vn(x,y,s):
    i=int(np.floor(x));j=int(np.floor(y));a=x-i;b=y-j;u=a*a*a*(a*(6*a-15)+10);v=b*b*b*(b*(6*b-15)+10)
    return 1.5*((_g(i,j,s,a,b)*(1-u)+_g(i+1,j,s,a-1,b)*u)*(1-v)+(_g(i,j+1,s,a,b-1)*(1-u)+_g(i+1,j+1,s,a-1,b-1)*u)*v)
@nb.njit(fastmath=True)
def fbm(x,y,s,o):
    a=.5;r=0.
    for k in range(o): r+=a*vn(x,y,s+k); x,y=1.6*x+1.2*y+3.1,-1.2*x+1.6*y+7.7; a*=.5
    return r
@nb.njit(fastmath=True)
def ridge(x,y,s,o):
    a=.5;r=0.;w=1.
    for k in range(o): q=1-abs(vn(x,y,s+k)); q=q*q*w; w=min(1.,max(0.,q*1.6)); r+=a*q; x,y=1.6*x+1.2*y+3.1,-1.2*x+1.6*y+7.7; a*=.5
    return r
@nb.njit(parallel=True,fastmath=True)
def terrain(X,Y,detail):
    o=np.empty(len(X))
    for q in nb.prange(len(X)):
        x,y=X[q],Y[q]; r=np.sqrt(x*x+y*y); z=1.5*fbm(x/70,y/70,1,3)*min(1.,.35+r/160)
        if detail>0:
            c,s=.83,.56; a,b=(x*c+y*s),(-x*s+y*c); f=max(0.,1-r/420)**1.5
            z+=f*(.115*ridge(a/8.5,b/2.7,20,2)-.05+.10*fbm(x/6,y/6,50,2))
        m=min(1.,max(0.,(r-900)/5200)); m=m*m*(3-2*m); z+=10*fbm(x/600,y/600,60,4)*min(1.,r/900)
        az=np.arctan2(y,x)*57.2958; da=min(abs(az-79),360-abs(az-79)); q0=min(1.,max(0.,(da-14)/34)); e=ridge(x/3300+1.7+.3*vn(x/2100,y/2100,81),y/3300+.4+.3*vn(x/2100,y/2100,82),70,9); z+=m*(1500*max(0.,e-.36)**1.25*(.30+.70*q0*q0*(3-2*q0))-25)+ (r*r/12.7e6 if False else 0.)
        o[q]=z
    return o
@nb.njit(parallel=True,fastmath=True)
def relief(X,Y):   # rock exposure mask noise
    o=np.empty(len(X))
    for q in nb.prange(len(X)): o[q]=fbm(X[q]/210,Y[q]/210,90,6)
    return o
# ---------- path: s metres along the trail, leader ends at s=0 heading +x
_s=np.arange(-330,60,.25)
_hd=np.interp(_s,[-330,-240,-170,-110,-62,-30,-12,60],[np.radians(a) for a in (10,-26,22,-30,14,-15,0,0)]); 
from scipy.ndimage import gaussian_filter1d as gf
_hd=gf(_hd,34,mode='nearest'); _px=np.cumsum(np.cos(_hd))*.25;_py=np.cumsum(np.sin(_hd))*.25;_i0=int(330/.25);_px-=_px[_i0];_py-=_py[_i0]; _hd=_hd-_hd[_i0]*0
def path(s,l=0.):
    s=np.asarray(s,float); h=np.interp(s,_s,_hd); return np.interp(s,_s,_px)-np.sin(h)*l,np.interp(s,_s,_py)+np.cos(h)*l,h
SNOW=.15                                   # hooves sink this far below the snow surface
LEAD_S=lambda f:(f-NF+1)/FPS*V0
# ---------- herd
def make_herd(seed=5):
    r=np.random.default_rng(seed); S=[];L=[];k=0
    for s0,l0 in ((-4.1,.45),(-5.6,-.95),(-7.9,.35),(-9.2,-.75),(-10.6,1.15)): S.append(s0);L.append(l0)
    q=-11.0
    while q>-38: S.append(q);L.append(np.interp(q,[-38,-11],[5.6,16.5])+r.uniform(-.8,.8)); q-=r.uniform(2.1,3.0)
    while len(S)<470 and k<60000:
        k+=1; s=-11-255*r.random()**1.12; w=.9+3.2*(1-np.exp((s+8)/34))+1.2*np.sin(s/19.)**2; lane=r.integers(-2,3)*.42; l=w*(lane+.22*r.normal())+.9*np.sin(s/13.)
        if s<-62 and r.random()<.33: l+=min(30.,(-62-s)*.23)+1.5*r.normal()
        d=np.abs(np.array(S)-s); e=np.abs(np.array(L)-l)
        if ((d<2.75)&(e<1.05)).any(): continue
        S.append(s);L.append(l)
    n=len(S); kind=r.choice([0,1,2,3,4],n,p=[.16,.34,.24,.16,.10]); kind[:9]=[1,3,2,1,0,3,1,2,0]; sc=np.where(kind==0,.99,np.where(kind==3,.95,np.where(kind==1,.89,.85)))*r.uniform(.96,1.04,n); sc=np.where(kind==4,r.uniform(.62,.72,n),sc)
    return dict(s=np.array(S),l=np.array(L),v=V0*r.uniform(.985,1.015,n),off=r.integers(0,T,n),scale=sc,ant=kind,n=n)
HERD=make_herd()
def herd_s(f): return HERD['s']+HERD['v']*(f-NF+1)/FPS
def ground(x,y): return terrain(np.atleast_1d(np.float64(x)),np.atleast_1d(np.float64(y)),0)
def xf(s,l,scale,sink):
    """body->world transforms, following the slope"""
    s=np.atleast_1d(s);l=np.atleast_1d(l); x,y,h=path(s,l); z=ground(x,y); e=.5; xa,ya,_=path(s+e,l); xb,yb,_=path(s-e,l); pit=-np.arctan2(ground(xa,ya)-ground(xb,yb),2*e)
    M=np.zeros((len(s),4,4)); M[:,3,3]=1
    for i in range(len(s)): M[i,:3,:3]=rig.Rz(h[i])@rig.Ry(pit[i])*np.broadcast_to(scale,len(s))[i]; M[i,:3,3]=(x[i],y[i],z[i]-sink)
    return M
def leader(f):
    t=f/FPS; g=lambda a,b:np.sin(t*a+b); M=rig.pose((f%T)/T,lift=.21,yaw=.035*g(.9,1.)+.02*g(2.1,0),nod=.03*g(.7,2.)+.012*g(2.6,1),roll=.02*g(1.1,.5),amp=float(np.interp(f,[250,350],[1.,.55]))); return M,xf(LEAD_S(f),0.,1.,SNOW)[0]
# ---------- hoof prints: (s,l,time[frames],radius)
def prints():
    out=[]
    def one(s_of0,v,l,off,sc,smin):
        stride=v*T/FPS
        for leg,ph in rig.PHASE.items():
            cx=(.42 if leg[0]=='F' else -.61)*sc; y=(.11 if leg[1]=='L' else -.11)*sc
            f0=-off-ph*T; k=np.arange(int((smin-s_of0)/stride)-2,int(NF/T)+3); fl=f0+k*T; fm=fl+rig.DUTY*T*.5; out.append(np.stack([s_of0+v*(fm-NF+1)/FPS+cx,np.full(len(k),l+y),fl,np.full(len(k),sc)],1))
    one(0.,V0,0.,0,1.,-300)
    for i in range(HERD['n']): one(HERD['s'][i],HERD['v'][i],HERD['l'][i],HERD['off'][i],HERD['scale'][i],HERD['s'][i]-NF/FPS-1-min(60,300+HERD['s'][i]))
    P=np.concatenate(out); r=np.random.default_rng(1); P[:,0]+=r.normal(0,.03,len(P)); P[:,1]+=r.normal(0,.03,len(P)); return P[np.argsort(P[:,0])]
@nb.njit(fastmath=True)
def stamp(P,f,s0,ds,ns,l0,dl,nl):
    A=np.zeros((ns,nl)); B=np.zeros((ns,nl))
    for q in range(len(P)):
        age=f-P[q,2]
        if age<-2: continue
        g=min(1.,(age+2)/4.); R=.085*P[q,3]; ci=(P[q,0]-s0)/ds; cj=(P[q,1]-l0)/dl; ri=int(.42/ds)+1; rj=int(.24/dl)+1
        for i in range(max(0,int(ci)-ri),min(ns,int(ci)+ri+2)):
            for j in range(max(0,int(cj)-rj),min(nl,int(cj)+rj+2)):
                u=(i-ci)*ds; v=(j-cj)*dl; us=u*(.55 if u<0 else .8); d=np.sqrt(us*us+v*v)/R
                A[i,j]+=g*np.exp(-d**3*.55)*1.5; B[i,j]+=g*np.exp(-((d-1.75)/.42)**2)*.5
    return A,B
PR=prints()
def trail(f,s0,s1,ds,l0,l1,dl):
    ns=int(round((s1-s0)/ds))+1; nl=int(round((l1-l0)/dl))+1; m=(PR[:,0]>s0-1)&(PR[:,0]<s1+1); A,B=stamp(PR[m],float(f),s0,ds,ns,l0,dl,nl)
    S,L=np.meshgrid(s0+ds*np.arange(ns),l0+dl*np.arange(nl),indexing='ij'); return S,L,-.150*(1-np.exp(-A*1.25))+.035*(1-np.exp(-B))*np.exp(-A)
# ---------- camera
def camera(f):
    t=f/FPS; k=lambda ts,vs:float(PI(ts,vs)(t))
    D=np.exp(k([0,2.6,5.,7.5,10.2,12.6,14.6,18.],np.log([84,75,45,19.5,7.6,3.85,3.10,2.62])))
    el=np.radians(k([0,2.6,5,9,12.6,18],[17.5,16.5,13.5,7.0,-2.4,-4.6])); az=np.radians(k([0,6,12.5,18],[-44,-47,-57,-62])); fl=k([0,5,12.6,18],[27,33,78,86])
    s=LEAD_S(f); x,y,h=path(s+1.12); zg=float(np.mean(ground(*path(s+1.12+np.linspace(-2.5,2.5,11))[:2]))); x0=np.array([x,y,zg-SNOW+1.21])
    C=x0+D*np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    yo=np.radians(k([0,2.6,5,7.5,10.2,12.6,18],[17,16,12,7.0,2.2,-3.2,-6.2])); po=np.radians(k([0,2.6,5,7.5,10.2,12.6,18],[8.6,8.2,5.6,1.8,.0,-.7,-1.25]))
    d=x0-C; a=np.arctan2(d[1],d[0])+yo; p=np.arctan2(d[2],np.hypot(d[0],d[1]))+po; tg=C+D*np.array([np.cos(p)*np.cos(a),np.cos(p)*np.sin(a),np.sin(p)])
    hand=.0011*np.array([np.sin(t*2.3)+.5*np.sin(t*5.1+1),np.sin(t*1.9+2)+.5*np.sin(t*4.3),.4*np.sin(t*2.7)])*min(D,12); return C,tg+hand,fl,D
def cam_basis(f):
    C,tg,fl,D=camera(f); d=tg-C; d/=np.linalg.norm(d); r=np.cross(d,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,d); return C,np.stack([r,u,-d],1),fl*W/36.,D
SUN_EL=np.radians(10.); SUN_AZ=np.radians(79.); SUN=np.array([np.cos(SUN_AZ)*np.cos(SUN_EL),np.sin(SUN_AZ)*np.cos(SUN_EL),np.sin(SUN_EL)])
