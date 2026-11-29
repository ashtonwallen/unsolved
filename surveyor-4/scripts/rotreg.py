"""Rotation(+scale) search between source chip and target around a coarse guess.
usage: rotreg.py SRC STAG row x TGT TTAG trow tx [PX=2] [HT=250] [SW=120]
(trow,tx) = coarse target raw strip coords. Prints best rotation, scale, NCC, refined target raw coords."""
import sys, json, numpy as np, cv2
from softlib import *
sf,st,sy,sx,tf,tt,gy,gx=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6],int(sys.argv[7]),int(sys.argv[8])
PX=float(sys.argv[9]) if len(sys.argv)>9 else 2.0; HT=float(sys.argv[10]) if len(sys.argv)>10 else 250; SW=float(sys.argv[11]) if len(sys.argv)>11 else 120
A,ma=load(sf,st); B,mb=load(tf,tt); ra,rb=ma['res'],mb['res']
def ori(m,y,x): return (y,m['ns']-1-x) if m['northup'] else ((m['line1']-m['line0'])-1-y,x)
def unori(m,r,c): return (r,m['ns']-1-c) if m['northup'] else ((m['line1']-m['line0'])-1-r,c)
r0,c0=ori(ma,sy,sx); r1,c1=ori(mb,gy,gx)
def prep(a,r,c,res,M):
    h=int(M/res); x=a[max(0,r-h):r+h,max(0,c-h):c+h]; oy,ox=r-max(0,r-h),c-max(0,c-h); v=np.nan_to_num(x,nan=np.nanmedian(x))
    f=res/PX; v=cv2.resize(v,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    v=np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(v,30/PX),(0,0),0.7),0.05)),-0.3,0.3).astype(np.float32)
    return v,oy*f,ox*f
Sa,oya,oxa=prep(A,r0,c0,ra,HT*1.6); Sb,oyb,oxb=prep(B,r1,c1,rb,HT+SW+20)
h=int(HT/PX); best=(-1,)
for sc in (0.96,0.98,1.0,1.02,1.04):
    for th in np.arange(-10,10.01,0.5):
        M=cv2.getRotationMatrix2D((oxa,oya),th,1.0); M[1]*=1; 
        M=np.array([[1,0,0],[0,sc,(1-sc)*oya]])@np.vstack([M,[0,0,1]])
        W=cv2.warpAffine(Sa,M,Sa.shape[::-1],flags=cv2.INTER_LINEAR)
        T=W[int(oya)-h:int(oya)+h,int(oxa)-h:int(oxa)+h]
        R=cv2.matchTemplate(Sb,T,cv2.TM_CCOEFF_NORMED); _,mx,_,(x,y)=cv2.minMaxLoc(R)
        if mx>best[0]: best=(mx,th,sc,y,x,R)
mx,th,sc,y,x,R=best
R2=R.copy(); R2[max(0,y-8):y+8,max(0,x-8):x+8]=-1
r=(y+h)/(rb/PX)+ (r1-oyb/(rb/PX)) ; c=(x+h)/(rb/PX)+(c1-oxb/(rb/PX))
ty,tx=unori(mb,int(round(r)),int(round(c)))
print(f'best rot {th:+.1f} deg, yscale {sc:.2f}: ncc {mx:.3f} (2nd peak {R2.max():.3f}); shift from guess {(r-r1)*rb:+.0f} m S, {(c-c1)*rb:+.0f} m E')
print(f'RESULT {tf} raw strip row {ty} sample {tx}')
