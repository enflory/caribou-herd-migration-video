"""Quiet synthesised ambience: wind, snow crunch on the leader's footfalls, exhale noise."""
import sys;sys.path.insert(0,'src')
import numpy as np, anim as an, rig, breath
from scipy.signal import butter,sosfilt
from scipy.io import wavfile
SR=48000; n=int(SR*an.NF/an.FPS); r=np.random.default_rng(2); t=np.arange(n)/SR
bp=lambda x,a,b,o=2: sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x)
slow=lambda k,s: np.interp(t,np.linspace(0,t[-1],k),np.random.default_rng(s).uniform(.35,1,k))
prox=np.interp(t,[0,5,8,11,13,18],[.02,.06,.22,.65,.9,1.])          # how near the microphone is to the leader
out=[]
for ch in range(2):
    w=bp(r.normal(size=n),70,420)*slow(14,3+ch)*.9+bp(r.normal(size=n),420,1100)*slow(22,9+ch)*.22; w/=np.abs(w).max(); x=.30*w*(1-.35*prox); out.append(x)
x=np.stack(out,1); fx=np.zeros(n)
for leg,ph in rig.PHASE.items():
    for k in range(-1,int(an.NF/an.T)+2):
        i=int((k*an.T-ph*an.T)/an.FPS*SR)
        if i<0 or i>=n-9000: continue
        L=int(SR*r.uniform(.13,.18)); e=np.linspace(0,1,L); g=(r.random(L)<.012+.02*e*(1-e)*4)*r.normal(size=L)*3+r.normal(size=L)*.30; c=bp(g,500,4200)*np.sin(np.pi*e**.6)**1.4; m=min(L,n-i); fx[i:i+m]+=c[:m]*prox[i]*r.uniform(.6,1)*.16
for s in breath.STARTS:
    i=int(s/an.FPS*SR); L=int(SR*26/an.FPS); e=np.linspace(0,1,L); c=(bp(r.normal(size=L),350,1500)+.35*bp(r.normal(size=L),1500,3800))*np.sin(np.pi*e**.62)**1.3; m=min(L,n-i); fx[i:i+m]+=c[:m]*prox[i]**1.6*.24
x+=fx[:,None]; x*=np.minimum(1,np.minimum(t/.8,(t[-1]-t)/.6))[:,None]; x=np.tanh(x*1.1); x*=.42/np.abs(x).max(); wavfile.write('out/audio.wav',SR,(x*32767).astype(np.int16)); print('peak %.2f'%np.abs(x).max(),'rms by 3s:',[round(float(x[int(a*SR):int((a+3)*SR)].std()),3) for a in range(0,18,3)])
