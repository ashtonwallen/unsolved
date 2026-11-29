"""Pyramid registration of a point (source raw strip row/sample) into a target strip, same lighting side (or sign -1).
Level 0: full-strip search at 4 m/px (500 m half template). Then 2, 1, native m/px with shrinking windows.
usage: preg.py SRC STAG row x TGT TTAG [sign=1] [outname]
prints target raw strip row/sample; writes ../out/soft/preg_{outname}.png (source | target, 300 m and 80 m)."""
import sys, json, numpy as np, cv2
from softlib import *
sf,st,sy,sx,tf,tt=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6]
SG=int(sys.argv[7]) if len(sys.argv)>7 else 1; name=sys.argv[8] if len(sys.argv)>8 else f'{sf}_{tf}_{sy}_{sx}'; CL=float(sys.argv[9]) if len(sys.argv)>9 else 0.25
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
A,ma,kya=load_sq(sf,st,idx[sf]); B,mb,kyb=load_sq(tf,tt,idx[tf]); ra,rb=ma['res'],mb['res']; print(f'aspect src {kya:.3f} tgt {kyb:.3f}')
def ori0(m,y,x): return orient_rc(m,y,x)
def ori(m,y,x):
    r,c=ori0(m,y,x); k=kya if m is ma else kyb; return int(round(r*k)),c
def unori(m,r,c):
    k=kya if m is ma else kyb; r=int(round(r/k)); return unorient_rc(m,r,c)
r0,c0=ori(ma,sy,sx)
import os
FL=os.environ.get('FLIPSRC','')
if FL=='lr': A=np.ascontiguousarray(A[:,::-1]); c0=A.shape[1]-1-c0
if FL=='ud': A=np.ascontiguousarray(A[::-1]); r0=A.shape[0]-1-r0
if FL=='rot': A=np.ascontiguousarray(A[::-1,::-1]); r0=A.shape[0]-1-r0; c0=A.shape[1]-1-c0
def scaled(a,res,PX,hpm):
    v=np.nan_to_num(a,nan=np.nanmedian(a)); f=res/PX
    c=cv2.resize(v,None,fx=f,fy=f,interpolation=cv2.INTER_AREA) if f<1 else v
    return np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(c,hpm/PX),(0,0),0.8),0.05)),-CL,CL).astype(np.float32)
def level(PX,HT,SW,hpm,guess):
    """template half HT m around source point; search +-SW m around guess (target oriented px), at PX m/px"""
    a=scaled(A,ra,PX,hpm); b=SG*scaled(B,rb,PX,hpm)
    R0,C0=r0*ra/PX,c0*ra/PX; h=int(HT/PX)
    ya,xa=int(max(0,R0-h)),int(max(0,C0-h)); T=a[ya:int(min(a.shape[0],R0+h)),xa:int(min(a.shape[1],C0+h))]; oy,ox=R0-ya,C0-xa
    if guess is None: yb,xb=0,0; S=b
    else:
        gr,gc=guess[0]*rb/PX,guess[1]*rb/PX; w=int(SW/PX)
        yb,xb=int(max(0,gr-oy-w)),int(max(0,gc-ox-w)); S=b[yb:int(gr-oy+T.shape[0]+w),xb:int(gc-ox+T.shape[1]+w)]
    R=cv2.matchTemplate(S,T,cv2.TM_CCOEFF_NORMED); _,mx,_,(x,y)=cv2.minMaxLoc(R)
    R2=R.copy(); k=max(3,int(30/PX)); R2[max(0,y-k):y+k,max(0,x-k):x+k]=-1; m2=R2.max() if R2.size>R2[R2==-1].size else -1
    # subpixel
    if 0<y<R.shape[0]-1 and 0<x<R.shape[1]-1:
        dy=0.5*(R[y-1,x]-R[y+1,x])/(R[y-1,x]-2*R[y,x]+R[y+1,x]+1e-9); dx=0.5*(R[y,x-1]-R[y,x+1])/(R[y,x-1]-2*R[y,x]+R[y,x+1]+1e-9)
    else: dy=dx=0
    r=(yb+y+dy+oy)*PX/rb; c=(xb+x+dx+ox)*PX/rb
    print(f'  {PX:4.2f} m/px tmpl +-{HT:.0f} m search +-{SW if guess is not None else "all"}: ncc {mx:.3f} 2nd {m2:.3f}')
    return (r,c),mx
GEO=len(sys.argv)>10 and sys.argv[10]=='geo'
if GEO:
    idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
    la,lo=rawgeo(idx[sf],ma,sy,sx); gy_,gx_=np.mgrid[0:mb['line1']-mb['line0']:20,0:mb['ns']:20]; L2,O2=rawgeo(idx[tf],mb,gy_,gx_)
    k=np.argmin((L2-la)**2+(O2-lo)**2); g0=ori(mb,int(gy_.ravel()[k]),int(gx_.ravel()[k])); print('geo guess (oriented)',g0)
    g,_=level(4,500,float(sys.argv[11]) if len(sys.argv)>11 else 600,60,g0)
else: g,_=level(4,500,None,60,None)
g,_=level(2,250,80,40,g)
g,_=level(1,120,20,25,g)
g,nf=level(max(ra,rb),60,6,15,g)
ty,tx=unori(mb,int(round(g[0])),int(round(g[1])))
print(f'RESULT {tf} raw strip row {ty} sample {tx}  final ncc {nf:.3f}')
def chip(a,r,c,res,M):
    h=int(M/2/res); r,c=int(round(r)),int(round(c)); ch=np.full((2*h,2*h),np.nan,np.float32); ys,xs=max(0,r-h),max(0,c-h); ye,xe=min(a.shape[0],r+h),min(a.shape[1],c+h)
    if ye>ys and xe>xs: ch[ys-(r-h):ye-(r-h),xs-(c-h):xe-(c-h)]=a[ys:ye,xs:xe]
    t=cv2.resize(to8(ch,0.5,99.7),(300,300),interpolation=cv2.INTER_CUBIC); return cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
rows=[]
for M in (300,80):
    t1,t2=chip(A,r0,c0,ra,M),chip(B,g[0],g[1],rb,M)
    for t,l in ((t1,f'{sf} i{ma["inc"]:.0f} {M}m'),(t2,f'{tf} i{mb["inc"]:.0f}')):
        cv2.line(t,(150,0),(150,299),(0,0,255),1) if M>100 else None; cv2.line(t,(0,150),(299,150),(0,0,255),1) if M>100 else cv2.circle(t,(150,150),14,(0,0,255),1); cv2.putText(t,l,(3,14),0,0.42,(0,255,255),1)
    rows.append(np.hstack([t1,t2]))
cv2.imwrite(f'../out/soft/preg_{name}.png',np.vstack(rows))
