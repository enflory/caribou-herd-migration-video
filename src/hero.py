import numpy as np, bl, rig
C=dict(np.load('data/caribou.npz')); A=dict(np.load('data/antlers.npz')); F=dict(np.load('data/fur.npz')); HO,RH=C['HO'],C['RH']
SV,SF=bl.sphere()
class Hero:
    """Leader: rebuilt every frame at full detail. transform: 4x4 body->world."""
    def __init__(s,sc,ant=0):
        s.sc=sc; s.hm=bl.hair_mat(); s.sk=bl.pbr('skin',rough=.75,attr='col'); s.am=bl.antler_mat(); s.em=bl.eye_mat(); s.o=[]; s.ant=ant; s.n=0
    def clear(s):
        import bpy
        for o in s.o:
            d=o.data; bpy.data.objects.remove(o); (bpy.data.meshes if isinstance(d,bpy.types.Mesh) else bpy.data.hair_curves).remove(d)
        s.o=[]
    def set(s,M,T,M2=None,T2=None,fps=24,wind=0.,frac=1.,blink=0.,ear=(0.,0.),sway=0.):
        s.clear(); MM=T[None]@M; V=(T2[None]@M2) if M2 is not None else None
        def dv(p0,p1): return None if p1 is None else (p1-p0)*fps
        def add(n,d): s.o.append(bl.obj('hero_'+n,d,s.sc))
        for k in ('body','head'):
            p=rig.skin(C[k+'_v'],C[k+'_i'],C[k+'_w'],MM); q=rig.skin(C[k+'_v'],C[k+'_i'],C[k+'_w'],V) if V is not None else None
            add(k,bl.mesh_data('h_'+k,p,C[k+'_f'],s.sk,F['skin_'+k],dv(p,q)))
        rg=lambda v,m: (v@m[:3,:3].T+m[:3,3]).astype(np.float32)
        def earm(side,m):    # ear flick about its base
            a=ear[0 if side=='L' else 1]; b=HO+RH@np.array([-.072,.052*(1 if side=='L' else -1),.046]); return m@rig.about(RH@rig.Rx(a*(1 if side=='L' else -1))@RH.T,b)
        for side in 'LR':
            v=A[f'ant{s.ant}{side}_v']; add('ant'+side,bl.mesh_data('h_a',rg(v,MM[6]),A[f'ant{s.ant}{side}_f'],s.am,None,dv(rg(v,MM[6]),rg(v,V[6]) if V is not None else None)))
            v=C[f'ear{side}_v']; m=earm(side,MM[6]); add('ear'+side,bl.mesh_data('h_e',rg(v,m),C[f'ear{side}_f'],s.sk,np.tile([.10,.075,.06],(len(v),1)),dv(rg(v,m),rg(v,earm(side,V[6])) if V is not None else None)))
            sg=1 if side=='L' else -1; v=HO+(SV*[.0212,.0212,.0212]+np.array([.020,sg*.0580,.0180]))@RH.T; add('eye'+side,bl.mesh_data('h_y',rg(v,MM[6]),SF,s.em,None,dv(rg(v,MM[6]),rg(v,V[6]) if V is not None else None)))
        if blink>.02:
            for sg in (1,-1):
                h=SV[:,2]>=-1e-6; v=SV*.0223; v=v@rig.Rx(-sg*(-1.15+2.35*blink)).T; ok=h[SF].all(1); v=HO+(v+np.array([.020,sg*.0580,.0180]))@RH.T; add('lid',bl.mesh_data('h_l',rg(v,MM[6]),SF[ok],s.sk,np.tile([.055,.038,.028],(len(v),1))))
        for k in ('head','neck','body','earL','earR','lash'):
            K=int(F[k+'.k']); n=len(F[k+'.i']); m=int(n*frac) if k!='lash' else n; p0=F[k+'.p'][:m*K]
            if sway and k=='neck':
                L=F[k+'.l'][:m]; t=np.tile(np.linspace(0,1,K)**2,m); ph=np.repeat(p0.reshape(m,K,3)[:,0]@np.array([9.,5.,7.]),K); a=np.repeat(np.clip(L-.06,0,.2),K)*t; p0=p0.copy(); p0[:,0]+=(a*(.16*np.sin(sway*2.1+ph)-.10)).astype(np.float32); p0[:,1]+=(a*.18*np.sin(sway*1.7+ph*1.3+1)).astype(np.float32)
            I,W=F[k+'.i'][:m],F[k+'.w'][:m]
            if k[:3]=='ear': mm=MM.copy(); mm[6]=earm(k[3],MM[6]); vv=None if V is None else V.copy(); 
            else: mm,vv=MM,V
            if k[:3]=='ear' and V is not None: vv[6]=earm(k[3],V[6])
            p=rig.skin(p0,I,W,mm,K); q=rig.skin(p0,I,W,vv,K) if vv is not None else None
            add(k,bl.hair_data('h_h'+k,p,F[k+'.c'][:m*K],F[k+'.r'][:m*K]*(frac**-.5),K,s.hm,dv(p,q)))
