"""Coarse-to-fine S6 registration. usage: s6_coarse.py srcfid:tag:rawy:rawx tgtfid:tag"""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
def ori(m,y,x):
    return (int(y),m['ns']-1-int(x)) if m['northup'] else ((m['line1']-m['line0'])-1-int(y),int(x))
def energy(a,res,px=4.0,blur_m=6.0):
    R=np.log(np.clip(hp(a,int(40/res)),0.05,None)); E=cv2.GaussianBlur(np.abs(R),(0,0),blur_m/res)
    f=res/px; return cv2.resize(E,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
sf,st,sy,sx=sys.argv[1].split(':'); tf,tt=sys.argv[2].split(':')
A,ma=load(sf,st); B,mb=load(tf,tt); ra,rb=idx[sf]['res'],idx[tf]['res']
r0,c0=ori(ma,sy,sx); PX=4.0
EA=energy(A,ra,PX); EB=energy(B,rb,PX); R0,C0=r0*ra/PX,c0*ra/PX
for Hm in (400,600,800):
    h=int(Hm/PX); y0,x0=max(0,int(R0)-h),max(0,int(C0)-h)
    T=EA[y0:int(R0)+h,x0:int(C0)+h]
    if T.shape[0]>EB.shape[0] or T.shape[1]>EB.shape[1]: continue
    r=cv2.matchTemplate(EB,T,cv2.TM_CCOEFF_NORMED); _,mx,_,(x,y)=cv2.minMaxLoc(r)
    r2=r.copy(); r2[max(0,y-25):y+25,max(0,x-25):x+25]=-1
    ry,rx=(y+R0-y0)*PX/rb,(x+C0-x0)*PX/rb
    raw=to_raw(mb,ry,rx); print(f'{tf} win {Hm}m ncc {mx:.3f} 2nd {r2.max():.3f} -> raw strip {int(raw[0]-mb["line0"])},{int(raw[1])}')
