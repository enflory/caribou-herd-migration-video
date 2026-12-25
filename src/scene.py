import sys; sys.path.insert(0,'src')
import bpy,numpy as np,math,time,os,bl,rig,hero,anim as an
F=hero.F; A=hero.A
def grid_faces(ns,nl): i=np.arange(ns*nl).reshape(ns,nl); return np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4).astype(np.int32)
def snow_mat():
    def bump(t,b):
        g=t.nodes.new('ShaderNodeNewGeometry'); n=t.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=9; n.inputs['Detail'].default_value=6; n.inputs['Roughness'].default_value=.62; t.links.new(g.outputs['Position'],n.inputs['Vector']); u=t.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value=.35; u.inputs['Distance'].default_value=.05; t.links.new(n.outputs[0],u.inputs['Height'])
        mp=t.nodes.new('ShaderNodeMapping'); mp.vector_type='TEXTURE'; mp.inputs['Rotation'].default_value=(0,0,math.atan2(.56,.83)); mp.inputs['Scale'].default_value=(2.3,.62,1.); t.links.new(g.outputs['Position'],mp.inputs['Vector']); w=t.nodes.new('ShaderNodeTexNoise'); w.noise_type='RIDGED_MULTIFRACTAL'; w.inputs['Scale'].default_value=1.; w.inputs['Detail'].default_value=3.; w.inputs['Roughness'].default_value=.5; w.inputs['Distortion'].default_value=.25; t.links.new(mp.outputs[0],w.inputs['Vector'])
        u2=t.nodes.new('ShaderNodeBump'); u2.inputs['Strength'].default_value=.8; u2.inputs['Distance'].default_value=.045; t.links.new(w.outputs[0],u2.inputs['Height']); t.links.new(u2.outputs[0],u.inputs['Normal']); t.links.new(u.outputs[0],b.inputs['Normal'])
    return bl.haze(bl.pbr('snow',rough=.62,attr='col',spec=.25,bump=bump),an.SUN)
S0,S1,L0,L1=-34.,10.,-6.,12.5
class Scene:
    def __init__(s,w,h,spp,threads):
        bpy.ops.wm.read_factory_settings(use_empty=True); s.sc=sc=bpy.context.scene; bl.cycles(sc,w,h,spp,threads,4); bl.world(sc,an.SUN,an.SUN_EL,.088,4.1)
        s.snow=snow_mat(); s.hero=hero.Hero(sc); s.herd=[]; s.patch=None; c=bpy.data.cameras.new('c'); s.cam=bl.obj('c',c,sc); sc.camera=s.cam; c.clip_end=40000; c.clip_start=.05
        s.terrain(); s.poses(); s.plants()
        sc.view_layers[0].use_pass_z=True; im=sc.render.image_settings
        if hasattr(im,'media_type'): im.media_type='MULTI_LAYER_IMAGE'
        im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; im.exr_codec='ZIP'
    def terrain(s):
        r=np.r_[0.,np.geomspace(.8,900,330)[:-1],np.arange(900,9500,42),np.geomspace(9500,22000,40)]; a=np.radians(np.r_[np.linspace(45,215,1500,endpoint=False),np.linspace(215,405,260,endpoint=False)]); nr,na=len(r),len(a); R,A_=np.meshgrid(r,a,indexing='ij'); X,Y=(R*np.cos(A_)).ravel()-14,(R*np.sin(A_)).ravel(); Z=an.terrain(X,Y,1)
        bx=(-322.,46.,-62.,150.); st=.30; gx=np.arange(bx[0],bx[1]+st,st); gy=np.arange(bx[2],bx[3]+st,st); GX,GY=[q.ravel() for q in np.meshgrid(gx,gy,indexing='ij')]; GZ=an.terrain(GX,GY,1); mg=np.minimum.reduce([GX-bx[0],bx[1]-GX,GY-bx[2],bx[3]-GY]); GZ-=.012*np.clip(1-mg/3,0,1)
        hid=(X>bx[0]+9)&(X<bx[1]-4)&(Y>bx[2]+4)&(Y<bx[3]-4); X0,Y0,Z0=X,Y,Z; X,Y,Z=GX,GY,GZ
        # lower the ground under the trail strips, which carry their own detailed mesh
        from scipy.spatial import cKDTree
        ps=np.arange(-300,S1,.5); px,py,_=an.path(ps); d,j=cKDTree(np.c_[px,py]).query(np.c_[X,Y],distance_upper_bound=60); ok=np.isfinite(d); j=np.where(ok,j,0); h=np.interp(ps[j],an._s,an._hd); lat=-(X-px[j])*np.sin(h)+(Y-py[j])*np.cos(h); st=ps[j]
        lo=np.where(st<S0,-13.,L0)+2.0; hi=np.where(st<S0,np.where(st<-60,39.,14.),L1)-2.0; ins=ok&(lat>lo)&(lat<hi)&(np.hypot(X-px[j],Y-py[j])<np.abs(lat)+.6)&(st<S1-2.6)&(st>-298); mf=grid_faces(len(gx),len(gy)); mf=mf[~ins[mf].any(1)]; bl.obj('mid',bl.mesh_data('mid',np.c_[X,Y,Z],mf,s.snow,np.tile([.86,.885,.93],(len(X),1))),s.sc); X,Y,Z=X0,Y0,Z0
        f=grid_faces(nr,na); i=np.arange(nr*na).reshape(nr,na); f=np.concatenate([f,np.stack([i[:-1,-1],i[1:,-1],i[1:,0],i[:-1,0]],-1).astype(np.int32)])
        V=np.c_[X,Y,Z]; t=V[f[:,:3]]; n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); nz=np.zeros(len(V)); np.add.at(nz,f[:,0],np.abs(n[:,2])/(np.linalg.norm(n,axis=1)+1e-9)); rr=np.hypot(X,Y); k=np.clip((.80+.22*an.relief(X,Y)-nz)/.15,0,1)*.85*(rr>1500); col=np.array([.86,.885,.93])*(1-k[:,None])+np.array([.105,.10,.105])*k[:,None]
        bl.obj('terrain',bl.mesh_data('terrain',V,f[~hid[f].any(1)],s.snow,col),s.sc)
        for s0,s1,ds,l0,l1,dl in ((-298,S0+.3,.11,-13,14,.10),(-298,-60,.2,13-.2,39,.16)): bl.obj('trail',s.strip(0,s0,s1,ds,l0,l1,dl),s.sc)
    def strip(s,f,s0,s1,ds,l0,l1,dl):
        S,L,d=an.trail(f,s0,s1,ds,l0,l1,dl); x,y,_=an.path(S.ravel(),L.ravel()); z=an.terrain(x,y,1); e=np.minimum.reduce([(L-l0),(l1-L),(S1-S)*1.0 if s1>=S1-.01 else S*0+9]).ravel(); z=z-.007*np.clip(1-e/2.,0,1); k=np.clip(-d.ravel()/.15,0,1)
        nz=an.terrain(x*9,y*9,0)*0; z=z+d.ravel()+.022*k*np.sin(x*31+3*np.sin(y*23))*np.sin(y*37+2*np.sin(x*17)); col=np.array([.86,.885,.93])*(1-.16*k[:,None]*np.array([.8,.95,1.15])); return bl.mesh_data('strip',np.c_[x,y,z],grid_faces(*S.shape)[:,::1],s.snow,col)
    def poses(s):
        s.far=[];s.hair=[];s.head=[];m=bl.pbr('coat',rough=.95,attr='col',spec=.05,vary=True); hm=bl.hair_mat('hairL',vary=True); am=bl.antler_mat(); s.ants=[]
        for p in range(an.T):
            M=rig.pose(p/an.T,lift=.20); s.far.append(bl.mesh_data(f'far{p}',rig.skin(F['far_v'],F['far_i'],F['far_w'],M),F['far_f'],m,F['far_c'])); s.head.append(M[6]); K=int(F['lod.k']); s.hair.append(bl.hair_data(f'lod{p}',rig.skin(F['lod.p'],F['lod.i'],F['lod.w'],M,K),F['lod.c'],F['lod.r'],K,hm))
        for k in range(4): v=[A[f'ant{k}{q}_v'] for q in 'LR']; f=[A[f'ant{k}{q}_f'] for q in 'LR']; s.ants.append(bl.mesh_data(f'ant{k}',np.concatenate(v),np.concatenate([f[0],f[1]+len(v[0])]),am))
        for d in s.far+s.hair+s.ants: d.use_fake_user=True
        from mathutils import Matrix; s.M4=Matrix
        for i in range(an.HERD['n']): s.herd.append((bl.obj(f'b{i}',s.far[0],s.sc),bl.obj(f'f{i}',s.hair[0],s.sc),bl.obj(f'a{i}',s.ants[an.HERD['ant'][i]],s.sc) if an.HERD['ant'][i]<4 else None))
    def plants(s):
        r=np.random.default_rng(9); from scipy.spatial import cKDTree; ps=np.arange(-300,30,1.); px,py,_=an.path(ps); tr=cKDTree(np.c_[px,py])
        c=np.r_[r.normal(0,60,(900,2))+[-40,10],r.uniform(-260,160,(1500,2))]; g=an.vn; den=np.array([g(a/22,b/22,5) for a,b in c]); d=tr.query(c)[0]; c=c[(d>7)&(den>.12)]; P=[];Cc=[];Rr=[]
        cam=np.array([an.camera(f)[0][:2] for f in range(0,an.NF,6)]); c=c[cKDTree(cam).query(c)[0]>3.]; n=16; c=np.repeat(c,n,0)+r.normal(0,.13,(len(c)*n,2)); z=an.terrain(c[:,0].copy(),c[:,1].copy(),1)-.04; H=r.uniform(.12,.55,len(c)); q=r.normal(0,.35,(len(c),2)); t=np.linspace(0,1,5)
        P=np.stack([c[:,0,None]+q[:,0,None]*H[:,None]*t+r.normal(0,.012,(len(c),5)),c[:,1,None]+q[:,1,None]*H[:,None]*t+r.normal(0,.012,(len(c),5)),z[:,None]+H[:,None]*t],-1).reshape(-1,3); col=np.tile([.085,.055,.040],(len(P),1)); m=bl.pbr('twig',(.085,.055,.04),.9); bl.obj('twigs',bl.hair_data('twigs',P,col,np.tile(.0045*(1-.7*t),len(c)),5,m),s.sc)
        # scattered spruce far off, for scale
        v=[];f=[];o=0; rn=np.random.default_rng(3)
        for k in range(9):
            a=np.linspace(0,2*np.pi,11,endpoint=False); R=(1-k/9)*.95*(1+.3*rn.normal(size=11)); zt=.6+k*.62; ring=np.c_[R*np.cos(a),R*np.sin(a),np.full(11,zt)-.18*R]; v+=[*ring,[0,0,zt+1.0]]; f+=[[o+i,o+(i+1)%11,o+11] for i in range(11)]; o+=12
        sp=bl.mesh_data('spruce',np.array(v),np.array(f),bl.haze(bl.pbr('spruce',(.022,.030,.026),.9),an.SUN)); N=5200; a=r.uniform(0,2*np.pi,N); R=np.sqrt(r.uniform(330**2,2600**2,N)); x,y=R*np.cos(a),R*np.sin(a); k=np.array([an.fbm(p/330,q/330,11,3) for p,q in zip(x,y)])>.06; x,y=x[k],y[k]; M=2600; a2=np.radians(r.uniform(88,158,M)); R2=r.normal(330,42,M)+30*np.sin(a2*9); k=np.array([an.fbm(p/90,q/90,12,3) for p,q in zip(R2*np.cos(a2),R2*np.sin(a2))])>-.12; nfar=len(x); x=np.r_[x,(R2*np.cos(a2))[k]]; y=np.r_[y,(R2*np.sin(a2))[k]]; z=an.terrain(x,y,0)
        for i in range(len(x)): e=bl.obj('t',sp,s.sc); h=r.uniform(.5,1.25)*(1.45 if i>=nfar else 1.); e.matrix_world=s.M4(((h*.8,0,0,x[i]),(0,h*.8,0,y[i]),(0,0,h,z[i]-.2),(0,0,0,1)))
    def frame(s,f):
        s.sc.cycles.seed=int(f)
        C,B,fpx,D=an.cam_basis(f); _,tg,fl,_=an.camera(f); s.cam.data.lens=fl; bl.look(s.cam,C,tg); d=s.cam.data.dof; d.use_dof=bool(D<30); M,T=an.leader(f)
        eye=T@M[6]@np.r_[hero.HO+hero.RH@np.array([.10,-.055,0]),1]; d.focus_distance=float(np.dot(eye[:3]-C,-B[:,2])); d.aperture_fstop=float(np.interp(D,[2.5,4,12,30],[5.0,5.0,3.2,2.8])); d.aperture_blades=0
        fr=float(np.interp(D,[5,14,40],[1,.45,.22])); bk=np.clip(1-abs(f-372)/4.5,0,1); t=f/24; s.hero.set(M,T,frac=fr,blink=bk,ear=(.10*np.sin(t*1.3)+.5*np.exp(-((t-13.2)/.10)**2),.10*np.sin(t*1.1+1)-.35*np.exp(-((t-15.9)/.12)**2)),sway=t+.01)
        if s.patch: m=s.patch.data; bpy.data.objects.remove(s.patch); bpy.data.meshes.remove(m)
        s.patch=bl.obj('patch',s.strip(f,S0,S1,.045,L0,L1,.05),s.sc)
        H=an.HERD; X=an.xf(an.herd_s(f),H['l'],H['scale'],an.SNOW); dist=np.linalg.norm(X[:,:3,3]-C,axis=1); view=(X[:,:3,3]-C)@B; vis=(-view[:,2]>-6)
        for i,(b,h,a) in enumerate(s.herd):
            p=int((f+H['off'][i])%an.T); m=s.M4(X[i].tolist()); near=dist[i]<24
            if b.data!=s.far[p]: b.data=s.far[p]
            if h.data!=s.hair[p]: h.data=s.hair[p]
            b.matrix_world=m; h.matrix_world=m; h.hide_render=bool(not near or not vis[i]); b.hide_render=False
            if a: a.matrix_world=s.M4((X[i]@s.head[p]).tolist())
if __name__=='__main__':
    a=sys.argv; scale=float(a[1]); spp=int(a[2]); th=int(a[3]); out=a[4]; frames=[int(x) for x in a[5].split(',')] if ',' in a[5] or ':' not in a[5] else list(range(*[int(x) for x in a[5].split(':')]))
    t0=time.time(); S=Scene(int(an.W*scale),int(an.Ht*scale),spp,th); print('scene',round(time.time()-t0,1),flush=True); os.makedirs(out,exist_ok=True)
    for f in frames:
        p=f'{out}/{f:04d}.exr'
        if os.path.exists(p): continue
        if len(a)>6:
            try: os.close(os.open(p+'.lock',os.O_CREAT|os.O_EXCL))
            except FileExistsError: continue
        t0=time.time(); S.frame(f); t1=time.time(); S.sc.render.filepath=os.getcwd()+'/'+p.replace('.exr','.tmp.exr'); bpy.ops.render.render(write_still=True); os.replace(p.replace('.exr','.tmp.exr'),p); print('frame',f,'build',round(t1-t0,1),'render',round(time.time()-t1,1),flush=True)
