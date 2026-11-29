"""Where does a strip really image? Big templates (+-HT m) at PX m/px, 4 orientations, searched across several target strips.
usage: wide_search.py SRC STAG 'row,x;row,x;...' TGT:TAG ... [env HT=1000 PX=8]"""
import sys, os, json, numpy as np, cv2
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
HT=float(os.environ.get('HT',1000)); PX=float(os.environ.get('PX',8))
sf,st=sys.argv[1],sys.argv[2]; pts=[tuple(map(int,p.split(','))) for p in sys.argv[3].split(';')]
def prep(fid,tag):
    A,m,ky=load_sq(fid,tag,idx[fid]); f=m['res']/PX; v=cv2.resize(A,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    return np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(v,150/PX),(0,0),0.8),0.05)),-0.3,0.3).astype(np.float32),m,ky
A,ma,kya=prep(sf,st); T={t:prep(*t.split(':')) for t in sys.argv[4:]}
for (y,x) in pts:
    r,c=orient_rc(ma,y,x); r=r*kya
    R0,C0=r*ma['res']/PX,c*ma['res']/PX; h=int(HT/PX)
    tp=A[int(max(0,R0-h)):int(R0+h),int(max(0,C0-h)):int(C0+h)]
    for fl,tt in (('none',tp),('lr',tp[:,::-1]),('ud',tp[::-1]),('rot',tp[::-1,::-1])):
        tt=np.ascontiguousarray(tt); best=None
        for k,(B,mb,kyb) in T.items():
            if B.shape[0]<=tt.shape[0] or B.shape[1]<=tt.shape[1]: continue
            Rm=cv2.matchTemplate(B,tt,cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm)
            R2=Rm.copy(); R2[max(0,py-6):py+6,max(0,px-6):px+6]=-1
            if best is None or mx>best[0]: best=(mx,R2.max(),k,py,px)
        print(f'pt {y},{x} flip {fl:4s}: best {best[0]:.3f} (2nd {best[1]:.3f}) in {best[2]} at coarse {best[3]},{best[4]}')
