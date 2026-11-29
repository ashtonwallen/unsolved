"""locate.py REF:TAG rawrow rawcol TGT:TAG [WIN=400] [PREP=signed|mag2] [SHIFT=dy,dx m]: find a known point of REF in TGT
(geometric prediction + optional shift, NCC of a +-100 m 1 m/px template over +-(WIN-100) m; scale fixes from xlib.SCALE).
Prints target oriented and raw strip coordinates, NCC and runner-up."""
import sys, os, numpy as np, cv2
from xlib import *
def mag2(a): return cv2.GaussianBlur(np.abs(np.log(np.maximum(hp(a,8),0.05))),(0,0),3).astype(np.float32)
P=mag2 if os.environ.get('PREP')=='mag2' else prep; SH=[float(v) for v in os.environ.get('SHIFT','0,0').split(',')]
def locate(R,rr,cc,T,WIN=400):
    r,c=orient_rc(R[1],rr,cc); la,lo=geo(R,np.array([r]),np.array([c])); t=crop1m(R,r,c,100)
    A,m,mj,d,ls=T; res=m['res']; pr,pc=inv(T,la,lo); pr=pr[0]+SH[0]/ls; pc=pc[0]+SH[1]/res; W=None
    for H in range(WIN,149,-50):
        W=crop1m(T,pr,pc,H)
        if W is not None and W.shape[0]>=2*H+1 and W.shape[1]>=2*H+1: break
        W=None
    if W is None or t is None: return None
    Rm=cv2.matchTemplate(P(W),P(t),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm); R2=Rm.copy(); R2[max(0,py-10):py+11,max(0,px-10):px+11]=-1
    tr,tc=pr+(py+100-H)/ls,pc+(px+100-H)/res; return int(round(tr)),int(round(tc)),round(mx,3),round(float(R2.max()),3),(py+100-H,px+100-H)
if __name__=='__main__':
    (rf,rt),(tf,tt)=sys.argv[1].split(':'),sys.argv[4].split(':'); WIN=int(sys.argv[5]) if len(sys.argv)>5 else 400
    R=setup(rf,rt); T=setup(tf,tt); o=locate(R,int(sys.argv[2]),int(sys.argv[3]),T,WIN)
    if o is None: print('out of strip')
    else: print(f'{tf}: oriented {o[0]},{o[1]} raw {unorient_rc(T[1],o[0],o[1])}  ncc {o[2]} 2nd {o[3]} offset m {o[4]}')
