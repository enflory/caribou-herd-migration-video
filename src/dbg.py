import sys; sys.path.insert(0,'src'); import scene,bpy,numpy as np,anim as an,time
S=scene.Scene(640,268,1,1); S.frame(150); dg=bpy.context.evaluated_depsgraph_get(); dg.update()
for l in (-15,-9,-6.5,-5.8,-5.,-4.2,-3.,0,8,12,14,20):
    x,y,_=an.path(-14.,l); r=S.sc.ray_cast(dg,(float(x),float(y),30),(0,0,-1)); print(l,r[4].name if r[4] else None,'z %.3f'%r[1][2],'terrain %.3f'%an.terrain(np.array([float(x)]),np.array([float(y)]),1)[0],'n',np.round(r[2],2))
