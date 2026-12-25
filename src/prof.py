import os
import sys; sys.path.insert(0,'src'); import scene,bpy,time
S=scene.Scene(1280,536,int(sys.argv[1]),2); S.sc.cycles.use_denoising=sys.argv[2]!='none'
if sys.argv[2]!='none': S.sc.cycles.denoising_prefilter=sys.argv[2]
S.sc.render.filepath=os.getcwd()+f'/out/prof{sys.argv[2]}.exr'
for f in (403,404): S.frame(f); t=time.time(); bpy.ops.render.render(write_still=True); print('PROF',sys.argv[1:],f,round(time.time()-t,1),flush=True)
