"""Sculpt a caribou from smooth-blended signed distance primitives -> meshes (.npz).
x forward, y left, z up, metres, hooves at z=0."""
import numpy as np, numba as nb
from skimage.measure import marching_cubes
from concurrent.futures import ThreadPoolExecutor
import sys, os
W=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); os.makedirs(W,exist_ok=True)

# ---- head frame
HO=np.array([1.06,0,1.27]); PITCH=np.radians(28)
U=np.array([np.cos(PITCH),0,-np.sin(PITCH)]); V=np.array([0,1.,0]); Wv=np.array([np.sin(PITCH),0,np.cos(PITCH)])
RH=np.stack([U,V,Wv],1)            # local->world columns
def H(p): return HO+RH@np.asarray(p,float)

BN=['pelvis','spine','chest','neck1','neck2','neck3','head','tail',
    'FL_hum','FL_rad','FL_can','FL_hoof','FR_hum','FR_rad','FR_can','FR_hoof',
    'HL_fem','HL_tib','HL_met','HL_hoof','HR_fem','HR_tib','HR_met','HR_hoof']
BI={n:i for i,n in enumerate(BN)}
P=[]   # type,op, a(3), b(3), r1,r2, R(9), k, bone
def cone(a,b,r1,r2,k,bone,op=0): P.append((0,op,np.array(a,float),np.array(b,float),r1,r2,np.eye(3),k,BI[bone]))
def ell(c,r,k,bone,R=np.eye(3),op=0): P.append((1,op,np.array(c,float),np.array(r,float),0,0,R,k,BI[bone]))

# torso
ell((0.25,0,0.93),(0.37,0.205,0.30),.10,'chest'); ell((-0.15,0,0.925),(0.50,0.235,0.275),.12,'spine')
ell((-0.52,0,0.965),(0.33,0.195,0.235),.10,'pelvis'); cone((0.33,0,1.15),(-0.05,0,1.12),.085,.085,.10,'chest')
cone((-0.05,0,1.115),(-0.32,0,1.10),.09,.09,.10,'spine'); cone((-0.30,0,1.10),(-0.72,0,1.09),.09,.09,.10,'pelvis'); ell((0.50,0,0.82),(0.18,0.125,0.175),.10,'chest')
cone((-0.82,0,1.06),(-0.90,0,0.95),.040,.030,.04,'tail')
# neck
cone((0.40,0,0.99),(0.62,0,1.04),.225,.180,.10,'neck1'); cone((0.62,0,1.04),(0.81,0,1.145),.180,.135,.08,'neck2')
cone((0.81,0,1.145),(0.96,0,1.245),.135,.092,.06,'neck3')
cone((0.60,0,0.92),(0.90,0,1.13),.10,.075,.08,'neck2')
for s,S in ((1,'L'),(-1,'R')):
    cone((.36,s*.105,1.05),(.36,s*.135,.74),.135,.090,.07,f'F{S}_hum')
    cone((.33,s*.135,.72),(.40,s*.115,.41),.078,.037,.05,f'F{S}_rad'); ell((.405,s*.115,.40),(.040,.036,.055),.03,f'F{S}_can')
    cone((.40,s*.115,.39),(.385,s*.11,.13),.031,.026,.03,f'F{S}_can'); ell((.383,s*.11,.13),(.037,.032,.040),.02,f'F{S}_can')
    cone((.385,s*.11,.125),(.425,s*.11,.055),.030,.034,.02,f'F{S}_hoof')
    for q in (-1,1): cone((.43,s*.11+q*.022,.040),(.485,s*.11+q*.018,.022),.028,.017,.006,f'F{S}_hoof')
    cone((-.56,s*.095,.99),(-.47,s*.135,.72),.165,.105,.08,f'H{S}_fem')
    cone((-.46,s*.135,.70),(-.72,s*.115,.485),.090,.040,.06,f'H{S}_tib'); ell((-.735,s*.115,.475),(.045,.034,.055),.03,f'H{S}_met')
    cone((-.725,s*.115,.46),(-.67,s*.11,.13),.034,.027,.03,f'H{S}_met'); ell((-.67,s*.11,.13),(.038,.032,.040),.02,f'H{S}_met')
    cone((-.67,s*.11,.125),(-.63,s*.11,.055),.030,.034,.02,f'H{S}_hoof')
    for q in (-1,1): cone((-.625,s*.11+q*.022,.040),(-.57,s*.11+q*.018,.022),.028,.017,.006,f'H{S}_hoof')
# head (local u fwd, v left, w up)
def hc(a,b,r1,r2,k,op=0): cone(H(a),H(b),r1,r2,k,'head',op)
def he(c,r,k,op=0,yaw=0,pit=0,rol=0):
    cy,sy=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(pit),np.sin(pit);cr,sr=np.cos(rol),np.sin(rol)
    R=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])@np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])@np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    ell(H(c),r,k,'head',RH@R,op)
he((-.040,0,.012),(.100,.071,.068),.03)
hc((.0,0,-.005),(.205,0,-.026),.067,.048,.03); hc((.0,0,.030),(.215,0,-.002),.041,.035,.03)
hc((-.045,0,-.055),(.175,0,-.074),.047,.026,.025)
he((.222,0,-.026),(.054,.054,.049),.025); he((.198,0,-.088),(.042,.032,.018),.020)
for s in (1,-1):
    he((-.020,s*.042,-.048),(.075,.027,.058),.03)
    he((.243,s*.032,-.010),(.030,.022,.027),.014)
    hc((-.012,s*.056,.044),(.050,s*.049,.037),.016,.013,.018)
    hc((.050,s*.050,-.012),(.115,s*.041,-.026),.019,.015,.02)
    hc((-.040,s*.036,.060),(-.052,s*.045,.092),.021,.019,.012)
    he((.020,s*.0585,.018),(.0275,.0250,.0245),.010)
    he((.0215,s*.0850,.0170),(.0215,.0220,.0118),.003,1,pit=-.22)
    hc((.258,s*.0420,-.017),(.274,s*.0300,-.008),.0055,.0080,.006,1)
    hc((.246,s*.0510,-.004),(.258,s*.0420,-.017),.0030,.0055,.006,1)
    hc((.268,s*.016,-.062),(.210,s*.053,-.068),.0045,.0045,.005,1)
    hc((.210,s*.053,-.068),(.130,s*.059,-.060),.0045,.0030,.005,1)
hc((.276,0,-.030),(.272,0,-.058),.0022,.0028,.006,1)

def pack(P):
    n=len(P); T=np.array([p[0] for p in P]);O=np.array([p[1] for p in P]);A=np.array([p[2] for p in P]);B=np.array([p[3] for p in P])
    r=np.array([[p[4],p[5]] for p in P],float);R=np.array([p[6] for p in P]);K=np.array([p[7] for p in P]);bo=np.array([p[8] for p in P]); return T,O,A,B,r,R,K,bo
@nb.njit(fastmath=True)
def prim(t,a,b,r,R,x,y,z):
    if t==0:
        bx,by,bz=b[0]-a[0],b[1]-a[1],b[2]-a[2]; px,py,pz=x-a[0],y-a[1],z-a[2]
        h=(px*bx+py*by+pz*bz)/(bx*bx+by*by+bz*bz+1e-12); h=min(1.,max(0.,h))
        return np.sqrt((px-h*bx)**2+(py-h*by)**2+(pz-h*bz)**2)-(r[0]+h*(r[1]-r[0]))
    px,py,pz=x-a[0],y-a[1],z-a[2]
    u=(R[0,0]*px+R[1,0]*py+R[2,0]*pz);v=(R[0,1]*px+R[1,1]*py+R[2,1]*pz);w=(R[0,2]*px+R[1,2]*py+R[2,2]*pz)
    k0=np.sqrt((u/b[0])**2+(v/b[1])**2+(w/b[2])**2); k1=np.sqrt((u/b[0]**2)**2+(v/b[1]**2)**2+(w/b[2]**2)**2)
    return k0*(k0-1.)/(k1+1e-9)
@nb.njit(fastmath=True)
def sdf(T,O,A,B,r,R,K,x,y,z):
    d=1e3; i=0; n=len(T)
    while i<n:
        if O[i]==1: i+=1; continue
        e=prim(T[i],A[i],B[i],r[i],R[i],x,y,z); k=K[i]
        if O[i]>=10:
            g=O[i]
            while i+1<n and O[i+1]==g: i+=1; e=min(e,prim(T[i],A[i],B[i],r[i],R[i],x,y,z))
        h=max(k-abs(d-e),0.)/k; d=min(d,e)-h*h*k*.25; i+=1
    for i in range(len(T)):
        if O[i]!=1: continue
        e=-prim(T[i],A[i],B[i],r[i],R[i],x,y,z); k=K[i]; h=max(k-abs(d-e),0.)/k; d=max(d,e)+h*h*k*.25
    return d
@nb.njit(parallel=True,fastmath=True)
def grid(T,O,A,B,r,R,K,lo,h,n):
    out=np.empty((n[0],n[1],n[2]),np.float32); S=8; N=len(T); hd=S*h*.8661
    bx,by,bz=(n[0]+S-1)//S,(n[1]+S-1)//S,(n[2]+S-1)//S
    for q in nb.prange(bx*by*bz):
        i0=(q//(by*bz))*S; j0=((q//bz)%by)*S; k0=(q%bz)*S
        cx,cy,cz=lo[0]+(i0+S/2)*h,lo[1]+(j0+S/2)*h,lo[2]+(k0+S/2)*h
        dc=sdf(T,O,A,B,r,R,K,cx,cy,cz)
        i1,j1,k1=min(i0+S,n[0]),min(j0+S,n[1]),min(k0+S,n[2])
        if abs(dc)>2.2*hd+.004: out[i0:i1,j0:j1,k0:k1]=dc; continue
        m=np.zeros(N,np.bool_)
        for p in range(N): m[p]=abs(prim(T[p],A[p],B[p],r[p],R[p],cx,cy,cz))<abs(dc)+K[p]+3.0*hd or (T[p]==1 and O[p]!=1)
        ix=np.nonzero(m)[0]; t,o,aa,bb,rr,Ra,ka=T[ix],O[ix],A[ix],B[ix],r[ix],R[ix],K[ix]
        for i in range(i0,i1):
            for j in range(j0,j1):
                for k in range(k0,k1): out[i,j,k]=sdf(t,o,aa,bb,rr,Ra,ka,lo[0]+i*h,lo[1]+j*h,lo[2]+k*h)
    return out
@nb.njit(parallel=True,fastmath=True)
def boned(T,A,B,r,R,bo,O,V,nbn):
    D=np.full((len(V),nbn),1e3)
    for q in nb.prange(len(V)):
        for i in range(len(T)):
            if O[i]: continue
            e=prim(T[i],A[i],B[i],r[i],R[i],V[q,0],V[q,1],V[q,2])
            if e<D[q,bo[i]]: D[q,bo[i]]=e
    return D
def mesh(pk,lo,hi,h):
    lo=np.array(lo,float);n=np.ceil((np.array(hi)-lo)/h).astype(int)+1
    g=grid(*pk[:7],lo,h,n); v,f,nr,_=marching_cubes(g,0.0); return (v*h+lo).astype(np.float32),f.astype(np.int32)
def weights(pk,V,tau=.022):
    D=boned(pk[0],pk[2],pk[3],pk[4],pk[5],pk[7],pk[1],V.astype(float),len(BN))
    L=[BI[n] for n in BN if n[1]=='L' and n[0] in 'FH'];Rr=[BI[n] for n in BN if n[1]=='R' and n[0] in 'FH']
    D[np.ix_(V[:,1]<0,L)]+=.5; D[np.ix_(V[:,1]>0,Rr)]+=.5
    t=np.where(np.arange(len(BN))<8,.05,tau)
    w=np.exp(-(D-D.min(1,keepdims=True))/t); w[w<.01]=0; w/=w.sum(1,keepdims=True)
    idx=np.argsort(-w,1)[:,:4]; ww=np.take_along_axis(w,idx,1); return idx.astype(np.int32),(ww/ww.sum(1,keepdims=True)).astype(np.float32)

# antlers: one side, head-local, as chained cones; webbing comes from the large blend radius
def antler(side,seed,scale=1.0,shovel=True):
    rng=np.random.default_rng(seed); Q=[]; G=[10]
    def chain(pts,rad,k):
        k=max(k,.022)
        from scipy.interpolate import CubicSpline
        pts=np.array(pts,float);t=np.linspace(0,1,len(pts));tt=np.linspace(0,1,6*len(pts));c=CubicSpline(t,pts)(tt);rr=np.interp(tt,t,rad)
        c+=rng.normal(0,.0006,c.shape)
        G[0]+=1
        for i in range(len(c)-1): Q.append((0,G[0],c[i],c[i+1],rr[i],rr[i+1],np.eye(3),k,0))
        return c
    s=scale
    beam=chain(np.array([(0,0,0),(-.10,.075,.08),(-.24,.17,.20),(-.33,.26,.38),(-.33,.33,.58),(-.21,.355,.76),(-.05,.33,.88),(.07,.29,.95)])*s,np.array([.0215,.0195,.0180,.0165,.0155,.0150,.0130,.0045]),.012)
    j=rng.normal(0,.018,(12,3))
    chain([beam[26],beam[26]+s*(np.array((-.06,.02,.09))+j[0]),beam[26]+s*(np.array((-.08,.02,.20))+j[1])],[.013,.011,.004],.030)
    chain([beam[32],beam[32]+s*(np.array((-.02,.0,.09))+j[2]),beam[32]+s*(np.array((.0,-.01,.21))+j[3])],[.013,.011,.004],.035)
    chain([beam[38],beam[38]+s*(np.array((.02,-.01,.07))+j[4]),beam[38]+s*(np.array((.07,-.03,.17))+j[5])],[.012,.010,.004],.035)
    chain([beam[20],beam[20]+s*(np.array((-.05,.01,.03))+j[6]*.5),beam[20]+s*(np.array((-.11,.015,.09))+j[7]*.5)],[.012,.009,.0035],.018)
    bez=chain([beam[4],beam[4]+s*np.array((.08,.05,.07)),beam[4]+s*np.array((.19,.075,.12)),beam[4]+s*np.array((.29,.06,.17))],[.0145,.0125,.0125,.004],.014)
    for a,b in (((.03,.0,.08),12),((.07,.01,.04),16),((.075,.0,-.02),15)): chain([bez[b],bez[b]+s*np.array(a)*.6,bez[b]+s*(np.array(a)*1.25+j[8]*.3)],[.011,.009,.0035],.030)
    if shovel:
        br=chain([beam[1],beam[1]+s*np.array((.07,-.018,.015)),beam[1]+s*np.array((.15,-.030,.02)),beam[1]+s*np.array((.225,-.030,.035))],[.013,.0105,.0105,.004],.012)
        for a,b in (((.035,.0,.055),12),((.05,.0,.03),16),((.045,.0,-.03),14)): chain([br[b],br[b]+s*np.array(a)*.6,br[b]+s*np.array(a)*1.2],[.009,.008,.003],.030)
    else: chain([beam[1],beam[1]+s*np.array((.05,-.0,.02)),beam[1]+s*np.array((.10,.0,.05))],[.012,.010,.004],.012)
    v,f=mesh(pack(Q),np.min([q[2] for q in Q],0)-.05,np.max([q[3] for q in Q],0)+.05,.0032 if scale>.9 else .004)
    v=v+np.array([-.052,.045,.088])
    if side<0: v=v*[1,-1,1];f=f[:,::-1]
    return (HO+v@RH.T).astype(np.float32),f.astype(np.int32)
def ear(side):
    # cupped leaf
    n,m=40,20;t=np.linspace(0,1,n);a=np.linspace(-1,1,m);T,A_=np.meshgrid(t,a,indexing='ij')
    wd=.036*np.sin(np.pi*np.clip(T*.90+.10,0,1))**.75*(1-.25*T); L=.128
    ax=np.array([-.50,.80,.36]);ax/=np.linalg.norm(ax); op=np.array([.80,.45,.10]);op-=ax*(op@ax);op/=np.linalg.norm(op); sd=np.cross(ax,op)
    cup=.020*(1-T*.55)
    pts=np.array([-.072,.052,.046])+T[...,None]*L*ax+(wd*A_)[...,None]*sd+((A_**2-.55)*cup*1.1-.010*T**2)[...,None]*op
    v=pts.reshape(-1,3);i=np.arange(n*m).reshape(n,m);q=np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4);f=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
    if side<0: v=v*[1,-1,1];f=f[:,::-1]
    return (HO+v@RH.T).astype(np.float32),f.astype(np.int32)
if __name__=='__main__':
    what=sys.argv[1]; out={}
    if what=='body':
        pk=pack(P); lo,hi=(-1.02,-.42,-.03),(1.50,.42,1.50)
        bv,bf=mesh(pk,lo,hi,.0075); lv,lf=mesh(pk,lo,hi,.018); hv,hf=mesh(pk,(.86,-.13,.98),(1.42,.13,1.42),.0024)
        ul=lambda v:(v-HO)@RH
        def keep(v,f,m):
            f=f[m[f].all(1)];u=np.unique(f);r=-np.ones(len(v),int);r[u]=np.arange(len(u));return v[u],r[f].astype(np.int32)
        bv,bf=keep(bv,bf,~((ul(bv)[:,0]>-.080)&(np.linalg.norm(bv-HO,axis=1)<.42)&(ul(bv)[:,2]>-.13)))
        a=ul(hv);hv,hf=keep(hv,hf,(a[:,0]>-.105)&(a[:,2]>-.15))
        for n,(v,f) in dict(body=(bv,bf),head=(hv,hf),lod=(lv,lf)).items():
            i,w=weights(pk,v);out|={n+'_v':v,n+'_f':f,n+'_i':i,n+'_w':w}; print(n,v.shape,f.shape)
        for s in (1,-1): v,f=ear(s);n='earL' if s>0 else 'earR';out|={n+'_v':v,n+'_f':f}
        np.savez(os.path.join(W,'caribou.npz'),HO=HO,RH=RH,**out)
    else:
        for k,(sc,sd,sh) in enumerate([(1.0,3,1),(.80,11,0),(.55,23,0),(.92,31,1)]):
            for s in (1,-1):
                v,f=antler(s,sd+(s<0)*100,sc,bool(sh) and s>0);n=f'ant{k}{"L" if s>0 else "R"}';out|={n+'_v':v,n+'_f':f};print(n,v.shape)
        np.savez(os.path.join(W,'antlers.npz'),**out)
