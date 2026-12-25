import os
import bpy,numpy as np,sys,math
from mathutils import Vector
D=dict(np.load('data/caribou.npz'))|dict(np.load('data/antlers.npz'))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
def add(n,col=(.35,.3,.26)):
    v,f=D[n+'_v'],D[n+'_f'];m=bpy.data.meshes.new(n);m.from_pydata(v.tolist(),[],f.tolist());m.shade_smooth();o=bpy.data.objects.new(n,m);sc.collection.objects.link(o)
    mt=bpy.data.materials.new(n);mt.diffuse_color=(*col,1);mt.use_nodes=True;mt.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(*col,1);m.materials.append(mt);return o
for n in ('body','head','earL','earR'): add(n)
for n in ('ant0L','ant0R'): add(n,(.45,.33,.22))
HO,RH=D['HO'],D['RH']
for s in (1,-1):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.0212,location=HO+RH@np.array([.020,s*.0575,.018]),segments=48,ring_count=24);o=bpy.context.object
    mt=bpy.data.materials.new('e');mt.use_nodes=True;b=mt.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(.01,.006,.004,1);b.inputs['Roughness'].default_value=.05;o.data.materials.append(mt)
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.7,.8,1,1);w.node_tree.nodes['Background'].inputs[1].default_value=.6
l=bpy.data.lights.new('s','SUN');l.energy=3;l.angle=.05;lo=bpy.data.objects.new('s',l);lo.rotation_euler=(math.radians(50),0,math.radians(20));sc.collection.objects.link(lo)
sc.render.engine='CYCLES';sc.cycles.samples=12;sc.cycles.use_denoising=True;sc.cycles.max_bounces=2;sc.render.threads_mode='FIXED';sc.render.threads=2
c=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',c);sc.collection.objects.link(co);sc.camera=co
views={'side':((.15,-7,1.0),(.15,0,.95),70,900,760),'q':((5.2,-4.2,1.5),(.3,0,.95),75,900,760),'face':((2.2,-1.5,1.25),(1.17,0,1.22),110,900,700),'prof':((1.18,-2.2,1.22),(1.17,0,1.20),110,900,700)}
for n in sys.argv[1:]:
    p,t,fl,x,y=views[n];co.location=p;co.rotation_euler=(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_euler();c.lens=fl;sc.render.resolution_x=x;sc.render.resolution_y=y;sc.render.filepath=f'//out/prev_{n}.png'.replace('//',os.getcwd()+'/');bpy.ops.render.render(write_still=True)
