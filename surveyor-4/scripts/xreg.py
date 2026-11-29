"""Register a candidate from one scanned strip into another strip (same sun side), show both.
usage: xreg.py OUTNAME SRC_FID y x TGT_FID [TGT_TAG=ell]   (y,x raw strip coords in SRC 'ell' strip)"""
import sys, json, numpy as np, cv2
from softlib import *
name,sf,sy,sx,tf=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; tt=sys.argv[6] if len(sys.argv)>6 else 'ell'; st=sys.argv[7] if len(sys.argv)>7 else 'ell'
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
A,ma=load(sf,st); B,mb=load(tf,tt); ra,rb=idx[sf]['res'],idx[tf]['res']
def ori(m,y,x): return (y,m['ns']-1-x) if m['northup'] else ((m['line1']-m['line0'])-1-y,x)
la,lo=rawgeo(idx[sf],ma,sy,sx); la,lo=float(la),float(lo)
# predicted target raw position: brute-force search of rawgeo over target strip grid
gy,gx=np.mgrid[0:mb['line1']-mb['line0']:50,0:mb['ns']:50]; L2,O2=rawgeo(idx[tf],mb,gy,gx)
k=np.argmin((L2-la)**2+(O2-lo)**2); ty,tx=int(gy.ravel()[k]),int(gx.ravel()[k])
r0,c0=ori(ma,sy,sx); r1,c1=ori(mb,ty,tx); s=ra/rb
SA=cv2.GaussianBlur(hp(A,int(25/ra)),(0,0),0.7); SB=cv2.GaussianBlur(hp(B,int(25/rb)),(0,0),0.7*s if s>1 else 0.7)
# coarse: 2 m/px, 600 m template, +-700 m search
PX=4.0 if len(sys.argv)<=9 else float(sys.argv[9])
def coarse(a,res):
    v=np.nan_to_num(a,nan=np.nanmedian(a)); f=res/PX
    c=cv2.resize(v,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); return cv2.GaussianBlur(hp(c,20),(0,0),1.0)
CA,CB=coarse(A,ra),coarse(B,rb)
R0,C0=r0*ra/PX,c0*ra/PX; R1,C1=r1*rb/PX,c1*rb/PX; h=int(sys.argv[8]) if len(sys.argv)>8 else 250; w=1100
ya,xa=int(max(0,R0-h)),int(max(0,C0-h)); T=CA[ya:int(R0+h),xa:int(C0+h)]
yb,xb=int(max(0,R1-w)),int(max(0,C1-w)); Sw=CB[yb:int(R1+w),xb:int(C1+w)]
R=cv2.matchTemplate(Sw.astype(np.float32),T.astype(np.float32),cv2.TM_CCOEFF_NORMED)
_,mx,_,(x,y)=cv2.minMaxLoc(R); R2=R.copy(); R2[max(0,y-10):y+10,max(0,x-10):x+10]=-1
cy_,cx_=(yb+y+(R0-ya))*PX/rb,(xb+x+(C0-xa))*PX/rb
print(f'{name}: coarse ncc {mx:.3f} 2nd {R2.max():.3f} offset from geo {(cy_-r1)*rb:.0f},{(cx_-c1)*rb:.0f} m')
r1,c1=int(cy_),int(cx_)
best=None
for Hm in (60,100):
    h=int(Hm/ra); T=SA[max(0,r0-h):r0+h,max(0,c0-h):c0+h]; oy,ox=r0-max(0,r0-h),c0-max(0,c0-h)
    T=cv2.resize(T,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    w=int(40/rb); y0,x0=max(0,r1-w-T.shape[0]//2),max(0,c1-w-T.shape[1]//2); Sw=SB[y0:r1+w+T.shape[0]//2,x0:c1+w+T.shape[1]//2]
    if Sw.shape[0]<=T.shape[0] or Sw.shape[1]<=T.shape[1]: continue
    R=cv2.matchTemplate(Sw.astype(np.float32),T.astype(np.float32),cv2.TM_CCOEFF_NORMED)
    _,mx,_,(x,y)=cv2.minMaxLoc(R)
    py,px=y0+y+oy*s, x0+x+ox*s
    print(f'  fine win {Hm}m ncc {mx:.3f}')
    if best is None or mx>best[0]: best=(mx,int(py),int(px))
_,py,px=best
def chip(a,r,c,res,M=60):
    h=int(M/2/res); ch=np.full((2*h,2*h),np.nan,np.float32); ys,xs=max(0,r-h),max(0,c-h); ye,xe=min(a.shape[0],r+h),min(a.shape[1],c+h)
    ch[ys-(r-h):ye-(r-h),xs-(c-h):xe-(c-h)]=a[ys:ye,xs:xe]; t=cv2.resize(to8(ch,0.5,99.5),(320,320),interpolation=cv2.INTER_CUBIC); return cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
t1,t2=chip(A,r0,c0,ra),chip(B,py,px,rb)
for t,lab in ((t1,f'{sf} i{idx[sf]["inc"]:.0f}'),(t2,f'{tf} i{idx[tf]["inc"]:.0f}')): cv2.circle(t,(160,160),20,(0,0,255),1); cv2.putText(t,lab,(3,14),0,0.45,(0,255,255),1)
w1,w2=chip(A,r0,c0,ra,300),chip(B,py,px,rb,300)
cv2.imwrite(f'../out/soft/xreg_{name}_{tf}.png',np.vstack([np.hstack([t1,t2]),np.hstack([w1,w2])]))
