import OpenEXR,numpy as np
def read(p):
    f=OpenEXR.File(p); rgb=z=None
    for part in f.parts:
        for n,c in part.channels.items():
            a=c.pixels
            if 'Combined' in n: rgb=(a if a.ndim==3 else None) if rgb is None else rgb
            if 'Depth' in n: z=a if a.ndim==2 else a[...,0]
    if rgb is None:
        ch={n:c.pixels for part in f.parts for n,c in part.channels.items()}; k=[n for n in ch if 'Combined' in n]; g=lambda s:[ch[n] for n in k if n.endswith(s)][0]; rgb=np.stack([g('.R'),g('.G'),g('.B')],-1)
    return rgb[...,:3].astype(np.float32),z.astype(np.float32)
_I=np.array([[.842479062253094,.0784335999999992,.0792237451477643],[.0423282422610123,.878468636469772,.0791661274605434],[.0423756549057051,.0784336,.879142973793104]])
_O=np.array([[1.19687900512017,-.0980208811401368,-.0990297440797205],[-.0528968517574562,1.15190312990417,-.0989611768448433],[-.0529716355144438,-.0980434501171241,1.15107367264116]])
def agx(c,ev=0.,sat=1.12,con=1.08):
    c=np.maximum(c,0)*2**ev@_I.T; x=np.clip((np.log2(np.maximum(c,1e-10))+12.47393)/(4.026069+12.47393),0,1); x2=x*x;x4=x2*x2
    y=15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232
    y=np.clip(y,0,1)**con; l=(y@[.2126,.7152,.0722])[...,None]; y=l+sat*(y-l); return np.clip(y@_O.T,0,1)      # display-referred (gamma 2.2)
