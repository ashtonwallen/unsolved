"""fitscale.py REF:TAG TGT:TAG lat lon [sign=both]: true pixel-scale factors (sx across-track, sy along-track) of TGT
relative to its index res / footprint line scale, by NCC of a +-150 m 1 m/px template from REF over a scale grid."""
import sys, os, numpy as np, cv2
from xlib import *
(rf,rt),(tf,tt)=sys.argv[1].split(':'),sys.argv[2].split(':'); la,lo=float(sys.argv[3]),float(sys.argv[4])
R=setup(rf,rt); S=setup(tf,tt); r0,c0=inv(R,np.array([la]),np.array([lo])); t=prep(crop1m(R,r0[0],c0[0],150))
r,c=inv(S,np.array([la]),np.array([lo])); A,m,mj,d,ls=S; res=m['res']; R0,C0=int(r[0]),int(c[0]); hy,hx=int(800/ls),int(800/res)
w=A[max(0,R0-hy):R0+hy,max(0,C0-hx):C0+hx].astype(np.float32); w=np.nan_to_num(w,nan=float(np.nanmedian(w)))
best=[]
for sx in np.arange(float(os.environ.get("SX0",0.5)),float(os.environ.get("SX1",1.31)),0.025):
  for sy in np.arange(float(os.environ.get("SY0",0.8)),float(os.environ.get("SY1",1.21)),0.025):
    W=prep(cv2.resize(w,(int(w.shape[1]*res*sx),int(w.shape[0]*ls*sy)),interpolation=cv2.INTER_AREA))
    for sg in (1,-1):
        Rm=cv2.matchTemplate(W,sg*t,cv2.TM_CCOEFF_NORMED); _,mx,_,p=cv2.minMaxLoc(Rm); best.append((round(mx,3),round(sx,3),round(sy,3),sg))
best.sort(reverse=True); print(tf,'best (ncc, sx, sy, sign):',best[:4],'| index res',res,'line scale',round(ls,3))
