"""Holiday-card copy: lays animated text over the finished frames. The picture itself is untouched."""
import sys, os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
S=2; W,H=1920,804; WHITE=(255,252,245); GOLD=(255,205,110); BLUE=(120,190,255)
def font(n,size,w=None):
    f=ImageFont.truetype(f'fonts/{n}.ttf',int(size*S))
    if w: f.set_variation_by_axes([w])
    return f
def line(spans,f,cx,y,track=0.):
    """RGBA layer (premultiplied colour, alpha) for one centred line; spans = [(text,colour)]"""
    im=Image.new('L',(W*S,H*S),0); col=np.zeros((H*S,W*S,3),np.float32); d=ImageDraw.Draw(im)
    if track: w=sum(d.textlength(c,font=f)+track*S for t,_ in spans for c in t)-track*S
    else: w=d.textlength(''.join(t for t,_ in spans),font=f)
    x=cx*S-w/2; out=np.zeros((H*S,W*S),np.float32); pre=''
    for t,c in spans:
        m=Image.new('L',im.size,0); e=ImageDraw.Draw(m)
        if track:
            for ch in t: e.text((x,y*S),ch,font=f,fill=255,anchor='ls'); x+=d.textlength(ch,font=f)+track*S
        else: e.text((cx*S-w/2+d.textlength(pre,font=f),y*S),t,font=f,fill=255,anchor='ls'); pre+=t
        a=np.asarray(m,np.float32)/255; col+=a[...,None]*np.array(c[::-1],np.float32); out=np.maximum(out,a)
    a=cv2.resize(out,(W,H),interpolation=cv2.INTER_AREA); c=cv2.resize(col,(W,H),interpolation=cv2.INTER_AREA)
    sh=np.clip(.62*cv2.GaussianBlur(a,(0,0),3)+.90*cv2.GaussianBlur(a,(0,0),12)+.45*cv2.GaussianBlur(a,(0,0),30),0,.60); return c,a,sh
lead=lambda t,cx,y,s=30: line([(t,WHITE)],font('Cinzel',s,600),cx,y,s*.22)
body=lambda sp,cx,y,s=72: line(sp,font('Cormorant-Italic',s,700),cx,y)
# (first frame, last frame, [layers with a stagger in frames], reveal style)
CARDS=[
 (16,101,[(lead('THIS HOLIDAY SEASON',960,76),0),(body([('a reminder of what reindeer really look like',WHITE)],960,150),7)],'rise'),
 (107,197,[(lead('EVERY WINTER',960,76),0),(body([('their eyes turn from ',WHITE),('gold',GOLD),(' to ',WHITE),('blue',BLUE)],960,150),7)],'rise'),
 (203,290,[(lead('OVER 700 MILES, ROUND TRIP',1500,76),0),(body([('the longest land',WHITE)],1500,148),7),(body([('migration on Earth',WHITE)],1500,216),10)],'rise'),
 (297,366,[(lead('AT THIS POINT,',1500,112),0),(body([('flying would just',WHITE)],1500,186),6),(body([('be showing off',WHITE)],1500,254),9)],'rise'),
 (372,9999,[(line([('Merry Christmas',WHITE)],font('GreatVibes',138),1420,226),0)],'write'),
]
ease=lambda x:(lambda t:t*t*(3-2*t))(min(1,max(0,x)))
NAVY=np.array([46,30,20],np.float32)
def draw(img,f):
    y=img.astype(np.float32)
    for a,b,L,style in CARDS:
        if not a<=f<=b: continue
        for (c,al,sh),d in L:
            k=ease((f-a-d)/14.); o=ease((b-f)/10.) if b<9000 else 1.
            if k*o<=0: continue
            if style=='write':
                xs=np.nonzero(al.max(0)>0)[0]; x0,x1=xs[0]-60,xs[-1]+90; p=x0+(x1-x0)*ease((f-a)/24.)*1.0; g=np.clip((p-np.arange(W))/90.+.0,0,1)[None,:]; g=np.broadcast_to(g,(H,W)).astype(np.float32); m=g
            else:
                M=np.float32([[1,0,0],[0,1,9*(1-k)]]); c,al,sh=[cv2.warpAffine(q,M,(W,H)) for q in (c,al,sh)] if k<1 else (c,al,sh); m=np.float32(k*o)
            s=(sh*m)[...,None]; y=y*(1-s)+NAVY*s; q=(al*m)[...,None]; y=y*(1-q)+c*(m[...,None] if np.ndim(m) else m)
    return np.clip(y+.5,0,255).astype(np.uint8)
if __name__=='__main__':
    dst=sys.argv[1]; os.makedirs(dst,exist_ok=True); r=sys.argv[2]; fr=range(*map(int,r.split(':'))) if ':' in r else [int(q) for q in r.split(',')]
    for f in fr: cv2.imwrite(f'{dst}/{f:04d}.png',draw(cv2.imread(f'out/png/{f:04d}.png'),f),[cv2.IMWRITE_PNG_COMPRESSION,1])
