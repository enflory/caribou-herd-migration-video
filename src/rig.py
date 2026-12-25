import numpy as np, numba as nb
from math import sin,cos,pi,atan2,sqrt,acos
BN=['pelvis','spine','chest','neck1','neck2','neck3','head','tail','FL_hum','FL_rad','FL_can','FL_hoof','FR_hum','FR_rad','FR_can','FR_hoof','HL_fem','HL_tib','HL_met','HL_hoof','HR_fem','HR_tib','HR_met','HR_hoof']
T_CYC=30; V0=1.0; FPS=24                       # frames per stride, speed (m/s) at scale 1
STRIDE=V0*T_CYC/FPS; DUTY=.60; SWEEP=STRIDE*DUTY
PHASE={'HL':0.,'FL':.75,'HR':.5,'FR':.25}      # leg lag: foot lands when (ph+PHASE)%1==0
def ss(x): x=min(1.,max(0.,x)); return x*x*x*(x*(6*x-15)+10)
def Ry(a): c,s=cos(a),sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c,s=cos(a),sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def Rx(a): c,s=cos(a),sin(a); return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def about(R,p,t=(0,0,0)): M=np.eye(4);M[:3,:3]=R;p=np.asarray(p,float);M[:3,3]=p-R@p+np.asarray(t,float);return M
REST={'F':dict(P=(.36,1.05),E=(.33,.72),K=(.405,.40),F=(.385,.13),cx=.40),'H':dict(P=(-.56,.99),E=(-.46,.71),K=(-.735,.475),F=(-.67,.13),cx=-.63)}
def foot(p,lift,sw):
    if p<DUTY: x=.5-p/DUTY; z=.03*ss((p/DUTY-.8)/.2); return x*sw,z,0.
    q=(p-DUTY)/(1-DUTY); x=-.5+ss(.08+q*.92)*1.0; return x*sw,lift*sin(pi*q**.75)**1.2+.03*(1-q),q
def ang(a,b): return atan2(-(b[1]-a[1]),b[0]-a[0])   # rotation about +Y maps x->-z for positive angle
def pose(ph,lift=.20,yaw=0.,nod=0.,roll=0.,sw=SWEEP,crouch=.025,breath=0.,amp=1.):
    M=np.zeros((24,4,4)); w=2*pi*ph
    root=np.eye(4); root[:3,:3]=Rx(amp*.018*sin(w+.6))@Ry(amp*.010*sin(2*w+.8)); root[2,3]=-crouch+amp*.013*cos(2*w+.4); root[1,3]=amp*.012*sin(w+.6)
    pel=root@about(Rz(.035*sin(w))@Rx(.02*sin(w)),(-.55,0,1.0)); che=root@about(Rz(-.030*sin(w+.5)),(.25,0,1.0))
    M[0]=pel;M[1]=root;M[2]=che;M[7]=pel@about(Ry(.12*sin(w*2)),(-.80,0,1.07))
    n=amp*.030*sin(2*w+2.2)
    M[3]=che@about(Ry(n+.02+nod*.3)@Rz(yaw*.2),(.42,0,1.0)); M[4]=M[3]@about(Ry(n*.6+nod*.3)@Rz(yaw*.25),(.66,0,1.06)); M[5]=M[4]@about(Ry(-n*.4+nod*.2)@Rz(yaw*.25),(.85,0,1.165))
    M[6]=M[5]@about(Ry(-n*.9+nod*.4)@Rz(yaw*.35)@Rx(roll),(.97,0,1.25))
    for li,leg in enumerate(('FL','FR','HL','HR')):
        r=REST[leg[0]]; par=che if leg[0]=='F' else pel; b=8+4*li; p=(ph+PHASE[leg])%1.; fx,fz,q=foot(p,lift,sw)
        P0,E0,K0,F0=[np.array(r[k]) for k in 'PEKF']; y=.12 if leg[1]=='L' else -.12
        Pw=(par@np.array([P0[0],y,P0[1],1]))[[0,2]]; Pwy=(par@np.array([P0[0],y,P0[1],1]))[1]
        Ft=np.array([r['cx']+fx,F0[1]+fz]); f=fx/(.5*sw); sg=1 if leg[0]=='F' else -1
        th=-(.20 if leg[0]=='F' else .24)*f-(.10*sin(pi*q) if q>0 else 0)
        R=Ry(th)[np.ix_([0,2],[0,2])]; Ew=Pw+R@(E0-P0)
        l1=np.linalg.norm(K0-E0); l2=np.linalg.norm(F0-K0); d=Ft-Ew; L=np.linalg.norm(d); mx=(l1+l2)*(.998 if leg[0]=='F' else .985)
        if L>mx: Ft=Ew+d*mx/L; d=Ft-Ew; L=mx
        a=acos(max(-1,min(1,(l1*l1+L*L-l2*l2)/(2*l1*L)))); base=atan2(d[1],d[0]); an=base+sg*a
        Kw=Ew+l1*np.array([cos(an),sin(an)])
        def seg(R0,R1,W0,W1,extra=0.):
            t=ang(W0,W1)-ang(R0,R1)+extra; m=np.eye(4); m[:3,:3]=Ry(t); c=np.array([R0[0],0,R0[1]]); m[:3,3]=np.array([W0[0],Pwy-y,W0[1]])-m[:3,:3]@c; return m
        M[b]=seg(P0,E0,Pw,Ew);M[b+1]=seg(E0,K0,Ew,Kw);M[b+2]=seg(K0,F0,Kw,Ft)
        hf=(.9*sin(pi*min(1,q*1.35)) if q>0 else .5*ss((p/DUTY-.8)/.2)); t=hf; m=np.eye(4); m[:3,:3]=Ry(t); m[:3,3]=np.array([Ft[0],Pwy-y,Ft[1]])-m[:3,:3]@np.array([F0[0],0,F0[1]]); M[b+3]=m
    return M
@nb.njit(parallel=True,fastmath=True)
def _skin(V,I,W,M,K,out):
    n=len(I)
    for q in nb.prange(n):
        A=np.zeros((3,4))
        for j in range(4):
            w=W[q,j]
            if w>0:
                for a in range(3):
                    for b in range(4): A[a,b]+=w*M[I[q,j],a,b]
        for k in range(K):
            i=q*K+k; x,y,z=V[i,0],V[i,1],V[i,2]
            for a in range(3): out[i,a]=A[a,0]*x+A[a,1]*y+A[a,2]*z+A[a,3]
def skin(V,I,W,M,K=1):
    out=np.empty_like(V); _skin(V,I,W,M.astype(np.float64),K,out); return out
