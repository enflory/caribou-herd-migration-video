import sys;sys.path.insert(0,'src')
import cv2,numpy as np,anim as an
v=cv2.VideoCapture(sys.argv[1] if len(sys.argv)>1 else 'videos/caribou_migration.mp4'); G=[]
while True:
    ok,x=v.read()
    if not ok: break
    G.append(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY))
def track(a,b,box):       # feature tracks inside a box, median shift
    y0,y1,x0,x1=box; m=np.zeros_like(a); m[y0:y1,x0:x1]=255; p=cv2.goodFeaturesToTrack(a,150,.01,9,mask=m)
    if p is None or len(p)<8: return (np.nan,np.nan)
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(31,31),maxLevel=3); d=(q-p)[s.ravel()==1].reshape(-1,2); return tuple(np.median(d,0))
def pred(f,g,px,z):       # where the camera path says a static point at depth z should move
    C,B,fp,_=an.cam_basis(f);C1,B1,f1,_=an.cam_basis(g);k=1.5;W,H=1920,804; r=B@np.array([(px[0]-W/2)/(fp*k),-(px[1]-H/2)/(fp*k),-1.]);q=(C+z*r-C1)@B1; return q[0]/-q[2]*f1*k+W/2-px[0],-q[1]/-q[2]*f1*k+H/2-px[1]
for name,a,b,box,z in (('wide: trees',40,64,(210,310,1000,1880),330),('mid: trees',205,229,(0,70,100,1800),330),('close: mountains',380,404,(330,480,1100,1850),5500)):
    c=((box[2]+box[3])/2,(box[0]+box[1])/2); M=np.array([track(G[f],G[f+1],box) for f in range(a,b)]); P=np.array([pred(f,f+1,c,z) for f in range(a,b)])
    e=M-P; print(name,'\n  measured x',M[:12,0].round(1),'\n  expected x',P[:12,0].round(1),'\n  measured y',M[:12,1].round(1),'\n  expected y',P[:12,1].round(1),'\n  error std',np.nanstd(e,axis=0).round(2),'px')
