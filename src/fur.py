"""Grow fur on the rest pose: strand shapes, colours, radii, bone weights -> data/fur.npz"""
import numpy as np, sys
from scipy.spatial import cKDTree
C=dict(np.load('data/caribou.npz')); HO,RH=C['HO'],C['RH']; rng=np.random.default_rng(7)
sst=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
mix=lambda a,b,t:a*(1-t[:,None])+np.asarray(b)*t[:,None]
def vnoise(p,f,seed=0):                       # cheap smooth value noise from sines
    r=np.random.default_rng(seed); o=np.zeros(len(p))
    for i in range(5): k=r.normal(0,f,3); o+=np.sin(p@k+r.uniform(0,6.28))
    return o/2.4
def normals(v,f):
    n=np.zeros((len(v),3));t=v[f];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    for i in range(3): np.add.at(n,f[:,i],fn)
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-12),fn
def neck_axis(x): return np.interp(x,[.30,.42,.66,.85,.97],[.95,1.0,1.06,1.165,1.25])
def fields(p,n,bone,kind):
    """length, flow direction, lift, colour, tip colour, density for rest points"""
    x,y,z=p.T; l=(p-HO)@RH; u,v,w=l.T; N=len(p); X=np.array
    b1=vnoise(p,9,1);b2=vnoise(p,28,2)
    # ---- body
    L=np.full(N,.056)*(1+.12*b1); col=np.tile([.185,.132,.092],(N,1)); flow=np.tile([-1.,0,-.35],(N,1)); lift=np.full(N,.55); den=np.ones(N)
    col=mix(col,(.115,.080,.056),sst(1.10,1.20,z)*.75)                           # dark dorsal line
    col=mix(col,(.30,.235,.175),sst(.98,.86,z+.02*b1)*.55*sst(.3,-.1,x))
    fl=np.exp(-((z-.795-.012*b1)/.060)**2)*sst(.42,.1,x)*sst(-.70,-.30,x); col=mix(col,(.095,.066,.047),fl*.8)
    bel=sst(.785,.675,z+.020*b2+.015*b1)*sst(-.9,-.6,x); col=mix(col,(.62,.56,.49),bel); L=L*(1+.5*bel)
    rump=sst(-.76,-.86,x+.02*b2)*sst(.80,.92,z); col=mix(col,(.66,.61,.54),rump); L=L*(1+.3*rump)
    # ---- neck / mane
    ne=sst(.26,.66,x+.05*b1+.03*b2); col=mix(col,(.60,.535,.445),ne*sst(1.32,1.05,z-.35*(x-.6))*.95+ne*.25*(1-sst(1.32,1.05,z-.35*(x-.6))))
    az=neck_axis(x); below=sst(.03,-.10,z-az)*sst(.40,.58,x); L=L+ne*.022+below*.112*(1+.25*b2)*(1-.55*sst(.88,1.0,x))
    flow=mix(flow,(-.75,0,-.85),ne*.8); flow=mix(flow,(-.25,0,-1.),below); lift=lift+.12*below
    # ---- legs
    up=np.isin(bone%4,[0]); leg=bone>=8; low=leg&(bone%4>=1); g=leg*sst(.80,.60,z)
    col=mix(col,(.105,.072,.050),g*(1-bel*.0)); inner=np.where(y*n[:,1]<0,1.,0.)*g; col=mix(col,(.33,.27,.21),inner*.7)
    L=L*(1-g)+g*(.012+.022*sst(.38,.70,z)); flow=mix(flow,(-.25,0,-1.),g); lift=lift*(1-g)+g*.30
    sock=g*np.exp(-((z-.115)/.045)**2); col=mix(col,(.60,.55,.48),sock*.9); L=L+sock*.012
    den=np.where(leg&(z<.052),0.,den); den=den*(1+g*1.2)
    # ---- head
    h=sst(-.150,-.030,u+.020*b1+.010*b2-.25*np.clip(-.06-w,0,.1))*(np.linalg.norm(l,axis=1)<.42)*(w>-.16)
    hc=np.tile([.205,.145,.100],(N,1))*(1+.18*b2[:,None]+.12*b1[:,None]); hc=mix(hc,(.095,.062,.041),sst(.050,.018,np.abs(v))*sst(-.01,.05,w+.10*u)*.85)   # dark bridge
    hc=mix(hc,(.27,.205,.150),sst(.02,-.05,w)*sst(.12,-.02,u)*.75); hc=mix(hc,(.100,.066,.045),sst(.10,.18,u)*.8)
    mz=sst(.196,.232,u+.007*b2-.10*np.abs(w+.03)); hc=mix(hc,(.58,.525,.465),mz*.88); hc=mix(hc,(.56,.50,.44),sst(-.072,-.088,w-.015*b2*.3)*sst(.05,.14,u)*.9)
    er=np.sqrt(((u-.021)/.040)**2+((w-.0172)/.0235)**2+((np.abs(v)-.075)/.05)**2); hc=mix(hc,(.30,.235,.18),np.exp(-((er-1.05)/.35)**2)*.38); hc=mix(hc,(.030,.020,.014),sst(.64,.54,er))
    hl=.0125+.014*sst(.02,-.07,u)+.012*sst(-.05,-.09,w)*sst(.20,.05,u); hl=hl*(1-.52*sst(.12,.23,u)); hl=np.where(er<1.05,np.minimum(hl,.0040+.006*sst(.6,1.05,er)),hl)
    hl=hl+.007*sst(-.085,-.10,w)*sst(.12,.18,u)
    nos=np.minimum.reduce([np.linalg.norm((l-np.array(q)*[1,0,1]-np.stack([0*v,np.sign(v)*q[1],0*v],1))*[1,1,1],axis=1) for q in ((.266,.036,-.0125),(.274,.030,-.008),(.258,.042,-.017),(.250,.0475,-.009))])
    hl=np.where(nos<.020,np.minimum(hl,.0022+.28*np.clip(nos-.007,0,1)),hl); hc=mix(hc,(.035,.024,.020),sst(.0115,.0075,nos))
    col=mix(col,hc,h); L=L*(1-h)+hl*h; lift=lift*(1-h)+h*(.34-.10*sst(.05,.2,u)); den=den*(1+3.2*h+2.0*h*sst(.15,.22,u)); den=np.where((h>.5)&((er<.53)|(nos<.0070)),0,den)
    side=np.stack([-np.ones(N),np.sign(v)*.25,-.25*sst(.02,-.06,w)+0*w],1); hf=side@RH.T; hf=mix(hf,(-.2,0,-1.),sst(-.03,-.075,w)*sst(.08,.0,u)*.6)
    flow=flow*(1-h[:,None])+hf*h[:,None]
    # frost on muzzle, chin, brow and a dusting along the back
    fr=h*(sst(.15,.26,u)*.45+.20*np.exp(-((er-1.05)/.25)**2)+.35*sst(-.05,-.10,w)*sst(.0,.1,u)); fr=fr+(1-h)*(1-g)*sst(.75,.97,n[:,2]+.06*b1)*.55
    tip=np.clip(col*1.55+.015,0,.85); fr=np.clip(fr*(.65+.6*rng.random(N)),0,.9)
    return dict(L=L,flow=flow,lift=lift,col=col,tip=tip,den=den,frost=fr)
def grow(vk,n,K,rad,clump,ksel=None,frizz=.10):
    v,f,I,Wt=(C[vk+s] for s in ('_v','_f','_i','_w')); vn,fn=normals(v,f); v=v.astype(float); ar=np.linalg.norm(fn,axis=1)/2
    cen=v[f].mean(1); nn=vn[f].mean(1); nn/=np.linalg.norm(nn,axis=1,keepdims=True); bone=I[f[:,0],0]; kind='head' if vk=='head' else 'body'
    F=fields(cen,nn,bone,kind if vk!='lod' else 'head'); wgt=ar*F['den']
    if ksel is not None: wgt=wgt*ksel(cen)
    t=rng.choice(len(f),n,p=wgt/wgt.sum()); r1=np.sqrt(rng.random(n));r2=rng.random(n); bc=np.stack([1-r1,r1*(1-r2),r1*r2],1)
    p=(v[f[t]]*bc[...,None]).sum(1); nr=(vn[f[t]]*bc[...,None]).sum(1); nr/=np.linalg.norm(nr,axis=1,keepdims=True); vi=f[t,bc.argmax(1)]
    G=fields(p,nr,I[vi,0],kind if vk!='lod' else 'head'); L=np.maximum(G['L']*rng.lognormal(0,.20,n),.0015)
    fl=G['flow']+.16*rng.normal(size=(n,3))+.18*np.stack([vnoise(p,16,k+5) for k in range(3)],1); ft=fl-nr*(fl*nr).sum(1,keepdims=True); ft/=np.linalg.norm(ft,axis=1,keepdims=True)+1e-9
    s=np.linspace(0,1,K); lf=G['lift'][:,None]; P=np.empty((n,K,3)); P[:,0]=p-nr*.0008; long=np.clip((L-.05)/.10,0,1)
    for k in range(1,K):
        m=(s[k]+s[k-1])/2; d=nr*(lf*1.35*(1-m)+.10)+ft*(.45+.75*m)+np.array([0,0,-1.])*(long[:,None]*1.1*m); d/=np.linalg.norm(d,axis=1,keepdims=True)
        P[:,k]=P[:,k-1]+d*(L/(K-1))[:,None]
    # clumps: tips drawn toward a shared guide strand
    m=max(8,n//clump); gi=rng.choice(n,m,replace=False); d,j=cKDTree(p[gi]).query(p); g=gi[j]; pull=(rng.random(n)*.45+.48)*np.exp(-(d/(.35*L[g]+.004))**2)
    off=(P[g]-P[g][:,:1])*(L/L[g])[:,None,None]; tgt=P[g][:,:1]+off; P=P+(tgt-P)*(pull[:,None]*s[None]**1.2)[...,None]
    P+=rng.normal(size=(n,1,3))*(L[:,None,None]*frizz)*(s[None,:,None]**2)+rng.normal(size=(n,K,3))*(L[:,None,None]*frizz*.25)*s[None,:,None]
    br=np.exp(rng.normal(0,.30,n)+rng.normal(0,.24,m)[j]); c=G['col'][:,None]*(1-s[None,:,None]**1.5)+G['tip'][:,None]*s[None,:,None]**1.5; c=c*br[:,None,None]
    fz=(G['frost'][:,None]*s[None]**.9)[...,None]; c=np.clip(c*(1-fz)+np.array([.80,.82,.86])*fz,0,.9)
    R=rad*(1+.6*long[:,None])*(1-.80*s[None]**1.7)*rng.uniform(.75,1.25,n)[:,None]*(1+.0*L[:,None]); R[L<.006]*=.7
    return dict(p=P.astype(np.float32).reshape(-1,3),c=c.astype(np.float32).reshape(-1,3),r=R.astype(np.float32).ravel(),i=I[vi],w=Wt[vi],k=np.int32(K),l=L.astype(np.float32))
def grow_ear(side,n):
    v,f=C[f'ear{side}_v'].astype(float),C[f'ear{side}_f']; vn,fn=normals(v,f); ar=np.linalg.norm(fn,axis=1); t=rng.choice(len(f),n,p=ar/ar.sum()); q=rng.dirichlet([1,1,1],n)
    p=(v[f[t]]*q[...,None]).sum(1); s=np.where(rng.random(n)<.5,1,-1); nr=vn[f[t,0]]*s[:,None]; base=v[:20].mean(0); ax=v[-20:].mean(0)-base; H=np.linalg.norm(ax); ax/=H; h=((p-base)@ax)/H
    ex=np.abs((f[t,0]%20)/19*2-1); K=5; L=.013+.010*ex**3+.010*(s*0+1)*(1-h)*.4; L*=rng.lognormal(0,.2,n); S=np.linspace(0,1,K)
    d=nr*.42+ax*(.85)+rng.normal(size=(n,3))*.22; d/=np.linalg.norm(d,axis=1,keepdims=True); P=p[:,None]+d[:,None]*(L[:,None]*S[None])[...,None]
    c=np.where((s*np.sign(1)>0)[:,None],[.16,.115,.082],[.40,.34,.28])*np.exp(rng.normal(0,.2,n))[:,None]; c=c[:,None]*(1+.6*S[None,:,None]); fz=(.35*rng.random(n)[:,None]*S[None]*ex[:,None]**2)[...,None]; c=c*(1-fz)+.8*fz
    return dict(p=P.astype(np.float32).reshape(-1,3),c=np.clip(c,0,.9).astype(np.float32).reshape(-1,3),r=(1.5e-4*(1-.8*S[None]**1.7)*np.ones((n,1))).astype(np.float32).ravel(),i=np.tile(np.int32([6,0,0,0]),(n,1)),w=np.tile(np.float32([1,0,0,0]),(n,1)),k=np.int32(K),l=L.astype(np.float32))
def lashes(n=70):
    o=[]
    for s in (1,-1):
        a=np.linspace(.12,np.pi-.05,n); ro=np.stack([.0215+.0215*np.cos(a),s*(.0835-.004*np.abs(np.cos(a))),.0165+.0135*np.sin(a)],1); d=np.stack([.55*np.cos(a)+.25,s*np.full(n,1.05),.45*np.sin(a)-.10],1)+rng.normal(size=(n,3))*.10; d/=np.linalg.norm(d,axis=1,keepdims=True)
        L=rng.uniform(.012,.020,n); S=np.linspace(0,1,5); q=ro[:,None]+d[:,None]*(L[:,None]*S)[...,None]; q[:,:,2]+=.35*L[:,None]*S**2; o.append(HO+q.reshape(-1,3)@RH.T)
    P=np.concatenate(o).astype(np.float32);N=2*n;S=np.linspace(0,1,5); c=np.tile((np.array([.03,.02,.015])*(1-S[:,None])+np.array([.5,.5,.52])*S[:,None])[None],(N,1,1))
    return dict(p=P,c=c.astype(np.float32).reshape(-1,3),r=np.tile(1.7e-4*(1-.8*S),N).astype(np.float32),i=np.tile(np.int32([6,0,0,0]),(N,1)),w=np.tile(np.float32([1,0,0,0]),(N,1)),k=np.int32(5),l=np.full(N,.015,np.float32))
out={}
def put(n,d): out.update({f'{n}.{k}':v for k,v in d.items()})
put('head',grow('head',150000,4,1.6e-4,16)); neck=lambda p:sst(.34,.50,p[:,0])*(p[:,2]>.55); put('neck',grow('body',95000,8,2.3e-4,40,neck)); put('body',grow('body',120000,5,3.0e-4,34,lambda p:1.02-neck(p)))
put('earL',grow_ear('L',9000));put('earR',grow_ear('R',9000));put('lash',lashes()); put('lod',grow('lod',26000,4,6.5e-4,10))
# far-distance shell: mesh pushed out by the fur depth, with matching colour
v,f=C['lod_v'].astype(float),C['lod_f'];vn,_=normals(v,f);G=fields(v,vn,C['lod_i'][:,0],'head');out['far_v']=(v+vn*(G['L']*.50)[:,None]).astype(np.float32);fr=G['frost'][:,None]*.6;out['far_c']=(((G['col']*.45+G['tip']*.55)*(1-fr)+.8*fr)).astype(np.float32)
vs,fs,cs,Is,Ws,o=[out['far_v']],[f],[out['far_c']],[C['lod_i']],[C['lod_w']],len(v)
for e in 'LR':
    a,b=C[f'ear{e}_v'],C[f'ear{e}_f'];vs.append(a);fs.append(b+o);cs.append(np.tile(np.float32([.17,.13,.10]),(len(a),1)));Is.append(np.tile(np.int32([6,0,0,0]),(len(a),1)));Ws.append(np.tile(np.float32([1,0,0,0]),(len(a),1)));o+=len(a)
out|=dict(far_v=np.concatenate(vs),far_f=np.concatenate(fs),far_c=np.concatenate(cs),far_i=np.concatenate(Is),far_w=np.concatenate(Ws))
for k in ('body','head'):
    v,f=C[k+'_v'].astype(float),C[k+'_f'];vn,_=normals(v,f);G=fields(v,vn,C[k+'_i'][:,0],k);l=(v-HO)@RH; er=np.sqrt(((l[:,0]-.021)/.040)**2+((l[:,2]-.0172)/.0235)**2+((np.abs(l[:,1])-.075)/.05)**2); out['skin_'+k]=mix(G['col']*.40,(.009,.007,.006),np.where(k=='head',sst(1.0,.62,er),0.)*np.ones(len(v))).astype(np.float32)
np.savez('data/fur.npz',**out); print({k:v.shape for k,v in out.items() if k.endswith('.p')})
