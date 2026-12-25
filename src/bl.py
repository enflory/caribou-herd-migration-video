import bpy, numpy as np, math
from mathutils import Vector, Matrix
def nodes(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); return m,t,o
def hair_mat(name='hair',attr='col',vary=False):
    m,t,o=nodes(name); a=t.nodes.new('ShaderNodeAttribute');a.attribute_name=attr; h=t.nodes.new('ShaderNodeBsdfHairPrincipled'); h.parametrization='COLOR'
    c=a.outputs['Color']
    if vary: c=vary_col(t,c)
    t.links.new(c,h.inputs['Color']); h.inputs['Roughness'].default_value=.38; h.inputs['Radial Roughness'].default_value=.55
    if 'Coat' in h.inputs: h.inputs['Coat'].default_value=0.
    h.inputs['Random Roughness'].default_value=.15
    d=t.nodes.new('ShaderNodeBsdfDiffuse'); t.links.new(c,d.inputs['Color']); x=t.nodes.new('ShaderNodeMixShader'); x.inputs[0].default_value=.30; t.links.new(h.outputs[0],x.inputs[1]);t.links.new(d.outputs[0],x.inputs[2]); t.links.new(x.outputs[0],o.inputs['Surface']); return m
def vary_col(t,c):
    i=t.nodes.new('ShaderNodeObjectInfo'); r=t.nodes.new('ShaderNodeMapRange'); r.inputs['To Min'].default_value=.62; r.inputs['To Max'].default_value=1.45; t.links.new(i.outputs['Random'],r.inputs['Value'])
    s=t.nodes.new('ShaderNodeHueSaturation'); t.links.new(c,s.inputs['Color']); t.links.new(r.outputs[0],s.inputs['Value']); s.inputs['Saturation'].default_value=.92; return s.outputs[0]
def pbr(name,col=None,rough=.8,attr=None,spec=.3,vary=False,bump=None):
    m,t,o=nodes(name); b=t.nodes.new('ShaderNodeBsdfPrincipled'); b.inputs['Roughness'].default_value=rough; b.inputs['Specular IOR Level'].default_value=spec
    if attr: a=t.nodes.new('ShaderNodeAttribute');a.attribute_name=attr; c=a.outputs['Color']; c=vary_col(t,c) if vary else c; t.links.new(c,b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value=(*col,1)
    if bump: bump(t,b)
    t.links.new(b.outputs[0],o.inputs['Surface']); return m
def antler_mat():
    def bump(t,b):
        tc=t.nodes.new('ShaderNodeTexCoord'); n=t.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=55; n.inputs['Detail'].default_value=5; n.inputs['Roughness'].default_value=.65; t.links.new(tc.outputs['Object'],n.inputs['Vector'])
        r=t.nodes.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.32; r.color_ramp.elements[0].color=(.15,.095,.058,1); r.color_ramp.elements[1].position=.72; r.color_ramp.elements[1].color=(.44,.33,.22,1); t.links.new(n.outputs[0],r.inputs[0]); t.links.new(r.outputs[0],b.inputs['Base Color'])
        g=t.nodes.new('ShaderNodeTexNoise'); g.inputs['Scale'].default_value=190; g.inputs['Detail'].default_value=3; t.links.new(tc.outputs['Object'],g.inputs['Vector']); u=t.nodes.new('ShaderNodeBump'); u.inputs['Strength'].default_value=.55; u.inputs['Distance'].default_value=.004; t.links.new(g.outputs[0],u.inputs['Height']); t.links.new(u.outputs[0],b.inputs['Normal'])
    return pbr('antler',(.2,.14,.1),.55,bump=bump)
def eye_mat():
    m=pbr('eye',(.010,.006,.0035),.05,spec=.20); return m
def mesh_data(name,v,f,mat=None,col=None,vel=None):
    m=bpy.data.meshes.new(name); n,k=len(v),len(f); m.vertices.add(n); m.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index',f.astype(np.int32).ravel()); m.polygons.add(k); m.polygons.foreach_set('loop_start',np.arange(0,f.size,f.shape[1],dtype=np.int32)); m.polygons.foreach_set('use_smooth',np.ones(k,bool)); m.update(calc_edges=True)
    if col is not None: a=m.attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[col,np.ones(n)].astype(np.float32).ravel())
    if vel is not None: a=m.attributes.new('velocity','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',vel.astype(np.float32).ravel())
    if mat: m.materials.append(mat)
    return m
def hair_data(name,p,c,r,K,mat,vel=None):
    n=len(p)//K; h=bpy.data.hair_curves.new(name); h.add_curves([int(K)]*n); h.attributes['position'].data.foreach_set('vector',p.astype(np.float32).ravel())
    a=h.attributes.get('radius') or h.attributes.new('radius','FLOAT','POINT'); a.data.foreach_set('value',r.astype(np.float32).ravel())
    a=h.attributes.new('col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[c,np.ones(len(c))].astype(np.float32).ravel())
    if vel is not None: a=h.attributes.new('velocity','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',vel.astype(np.float32).ravel())
    h.materials.append(mat); return h
def obj(name,data,sc): o=bpy.data.objects.new(name,data); sc.collection.objects.link(o); return o
def sphere(nu=48,nv=24):
    a=np.linspace(0,2*np.pi,nu,endpoint=False);b=np.linspace(0,np.pi,nv+1); A,B=np.meshgrid(a,b); v=np.stack([np.sin(B)*np.cos(A),np.sin(B)*np.sin(A),np.cos(B)],-1).reshape(-1,3); i=np.arange((nv+1)*nu).reshape(nv+1,nu); f=np.stack([i[:-1],i[1:],np.roll(i,-1,1)[1:],np.roll(i,-1,1)[:-1]],-1).reshape(-1,4); return v,f
def look(cam,p,t,roll=0): cam.matrix_world=Matrix.Translation(Vector(p))@(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_matrix().to_4x4()
def cycles(sc,w,h,spp,threads=0,bounce=5):
    sc.render.engine='CYCLES'; c=sc.cycles; c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=.02; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_prefilter='FAST'
    c.max_bounces=bounce; c.diffuse_bounces=2; c.glossy_bounces=2; c.transmission_bounces=bounce; c.transparent_max_bounces=6; c.volume_bounces=0; c.caustics_reflective=False; c.caustics_refractive=False; c.sample_clamp_indirect=4
    sc.cycles_curves.shape='RIBBONS'; sc.cycles_curves.subdivisions=2; sc.render.use_persistent_data=True
    sc.render.resolution_x=w; sc.render.resolution_y=h; sc.render.resolution_percentage=100
    if threads: sc.render.threads_mode='FIXED'; sc.render.threads=threads
def world(sc,sun_dir,elev,strength=1.,sun=1.):
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; t=w.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputWorld'); b=t.nodes.new('ShaderNodeBackground'); s=t.nodes.new('ShaderNodeTexSky')
    kinds=[e.identifier for e in s.bl_rna.properties['sky_type'].enum_items]; s.sky_type='MULTIPLE_SCATTERING' if 'MULTIPLE_SCATTERING' in kinds else kinds[-1]
    s.sun_disc=False; s.sun_elevation=elev; s.sun_rotation=math.atan2(sun_dir[0],sun_dir[1]); s.altitude=300
    for k,v in (('air_density',1.),('dust_density',1.2),('aerosol_density',1.2),('ozone_density',1.5)):
        if hasattr(s,k): setattr(s,k,v)
    b.inputs[1].default_value=strength; t.links.new(s.outputs[0],b.inputs[0]); t.links.new(b.outputs[0],o.inputs[0])
    l=bpy.data.lights.new('sun','SUN'); l.energy=sun; l.angle=math.radians(1.0); l.color=(1.,.72,.44); lo=obj('sun',l,sc); d=Vector(sun_dir); lo.rotation_euler=d.to_track_quat('Z','Y').to_euler(); return w,lo

def haze(m,sun):
    """aerial perspective inside the shader, so it stays correct through depth of field"""
    t=m.node_tree; o=[n for n in t.nodes if n.type=='OUTPUT_MATERIAL'][0]; s=o.inputs['Surface'].links[0].from_socket; N=t.nodes.new
    def math_(op,x,y=None):
        n=N('ShaderNodeMath'); n.operation=op
        for i,v in enumerate((x,y)):
            if v is None: continue
            if isinstance(v,(int,float)): n.inputs[i].default_value=v
            else: t.links.new(v,n.inputs[i])
        return n.outputs[0]
    d=N('ShaderNodeCameraData').outputs['View Distance']; f=math_('SUBTRACT',1.,math_('EXPONENT',math_('MULTIPLY',d,-1/12000.)))
    g=N('ShaderNodeNewGeometry'); dp=N('ShaderNodeVectorMath'); dp.operation='DOT_PRODUCT'; t.links.new(g.outputs['Incoming'],dp.inputs[0]); dp.inputs[1].default_value=[-float(v) for v in sun]
    w=math_('POWER',math_('MAXIMUM',dp.outputs['Value'],0.),5.); c=N('ShaderNodeMix'); c.data_type='RGBA'; t.links.new(w,c.inputs[0]); c.inputs[6].default_value=(.36,.42,.52,1); c.inputs[7].default_value=(.78,.66,.54,1)
    e=N('ShaderNodeEmission'); t.links.new(c.outputs[2],e.inputs['Color']); x=N('ShaderNodeMixShader'); lp=N('ShaderNodeLightPath'); t.links.new(math_('MULTIPLY',f,lp.outputs['Is Camera Ray']),x.inputs[0]); t.links.new(s,x.inputs[1]); t.links.new(e.outputs[0],x.inputs[2]); t.links.new(x.outputs[0],o.inputs['Surface']); m.cycles.emission_sampling='NONE'; return m
