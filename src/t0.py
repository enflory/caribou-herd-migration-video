import os
import bpy,time
print(bpy.app.version_string)
sc=bpy.context.scene
sc.render.engine='CYCLES'
sc.cycles.samples=32
sc.cycles.use_denoising=True
print([ (i.identifier) for i in type(sc.cycles).bl_rna.properties['denoiser'].enum_items] if 'denoiser' in type(sc.cycles).bl_rna.properties else 'n/a')
sc.render.resolution_x=1280;sc.render.resolution_y=536
sc.render.filepath=os.getcwd()+'/out/t0.png'
t=time.time();bpy.ops.render.render(write_still=True);print('t',time.time()-t)
hc=bpy.data.hair_curves.new('h');print(hc)
import openvdb
print('vdb ok')
