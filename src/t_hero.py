import os
import sys; sys.path.insert(0,'src')
import bpy,numpy as np,math,time,bl,rig,hero
view,th,spp=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); ph=float(sys.argv[4]) if len(sys.argv)>4 else .15
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
VW={'face':((2.55,-2.0,1.28),(1.10,0,1.20),95,960,540),'side':((.2,-6.5,1.1),(.2,0,.95),62,960,600),'q':((4.6,-3.9,1.2),(.35,0,.90),70,960,600),'prof':((1.15,-2.4,1.2),(1.10,0,1.20),95,960,540)}
p,t,fl,w,h=VW[view]; bl.cycles(sc,w,h,spp,th)
el=math.radians(11); az=math.radians(80); sd=np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)]); bl.world(sc,sd,el,.10,3.2)
g=bl.mesh_data('g',np.array([[-60,-60,.14],[60,-60,.14],[60,60,.14],[-60,60,.14.real]]),np.array([[0,1,2,3]]),bl.pbr('snow',(.86,.88,.92),.6)); bl.obj('g',g,sc)
H=hero.Hero(sc); t0=time.time(); H.set(rig.pose(ph),np.eye(4),frac=1.); print('build',time.time()-t0)
c=bpy.data.cameras.new('c'); co=bl.obj('c',c,sc); sc.camera=co; c.lens=fl; bl.look(co,p,t); sc.view_settings.view_transform='AgX'; sc.view_settings.exposure=.9
sc.render.filepath=os.getcwd()+f'/out/h_{view}.png'; t0=time.time(); bpy.ops.render.render(write_still=True); print('render',view,time.time()-t0)
