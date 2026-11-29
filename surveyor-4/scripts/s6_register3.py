"""Direct NCC registration from a located S6 context in a similar-lighting frame.
usage: s6_register3.py srcfid:tag:rawy:rawx tgtfid:tag [sign]"""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
sf,st,sy,sx=sys.argv[1].split(':'); tf,tt=sys.argv[2].split(':'); sign=float(sys.argv[3]) if len(sys.argv)>3 else 1
A,ma=load(sf,st); B,mb=load(tf,tt); ra,rb=idx[sf]['res'],idx[tf]['res']
if ma['northup']: r0,c0=int(sy),ma['ns']-1-int(sx)
else: r0,c0=(ma['line1']-ma['line0'])-1-int(sy),int(sx)
s=ra/rb
EB=cv2.GaussianBlur(hp(B,int(30/rb)),(0,0),1)
for Hm in (100,150,250):
    Hh=int(Hm/ra); y0=max(0,r0-Hh); x0=max(0,c0-Hh)
    T=cv2.GaussianBlur(hp(A,int(30/ra)),(0,0),1)[y0:r0+Hh,x0:c0+Hh]
    T=cv2.resize(T,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)*sign
    r=cv2.matchTemplate(EB.astype(np.float32),T.astype(np.float32),cv2.TM_CCOEFF_NORMED)
    _,mx,_,(x,y)=cv2.minMaxLoc(r); r2=r.copy(); r2[max(0,y-60):y+60,max(0,x-60):x+60]=-1
    ry,rx=y+(r0-y0)*s, x+(c0-x0)*s
    raw=to_raw(mb,ry,rx); print(f'{tf} win {Hm}m ncc {mx:.3f} 2nd {r2.max():.3f} -> raw strip {int(raw[0]-mb["line0"])},{int(raw[1])}')
