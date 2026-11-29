"""Coarse+fine registration of a point from a source strip into a target strip, allowing reversed lighting
(sign=-1 correlates against the negated high-pass image). Searches the whole target strip.
usage: xneg.py SRC STAG row x TGT TTAG [half_m=400] [PX=4] [sign=auto]
row,x = raw strip row and raw sample in the source strip. Prints target raw strip row/sample and lat/lon."""
import sys, json, numpy as np, cv2
from softlib import *
sf,st,sy,sx,tf,tt=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6]
HM=float(sys.argv[7]) if len(sys.argv)>7 else 400; PX=float(sys.argv[8]) if len(sys.argv)>8 else 4.0
SG=sys.argv[9] if len(sys.argv)>9 else 'auto'
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
A,ma=load(sf,st); B,mb=load(tf,tt); ra,rb=ma['res'],mb['res']
def ori(m,y,x): return (y,m['ns']-1-x) if m['northup'] else ((m['line1']-m['line0'])-1-y,x)
def unori(m,r,c): return (r,m['ns']-1-c) if m['northup'] else ((m['line1']-m['line0'])-1-r,c)
r0,c0=ori(ma,sy,sx)
def coarse(a,res):
    v=np.nan_to_num(a,nan=np.nanmedian(a)); f=res/PX
    c=cv2.resize(v,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); return cv2.GaussianBlur(hp(c,60/PX),(0,0),0.8).astype(np.float32)
CA,CB=coarse(A,ra),coarse(B,rb)
R0,C0=r0*ra/PX,c0*ra/PX; h=int(HM/PX)
ya,xa=int(max(0,R0-h)),int(max(0,C0-h)); ye,xe=int(min(CA.shape[0],R0+h)),int(min(CA.shape[1],C0+h))
T=CA[ya:ye,xa:xe]; oy,ox=R0-ya,C0-xa
res={}
for sg in ([1,-1] if SG=='auto' else [int(SG)]):
    R=cv2.matchTemplate(sg*CB,T,cv2.TM_CCOEFF_NORMED); _,mx,_,(x,y)=cv2.minMaxLoc(R)
    R2=R.copy(); R2[max(0,y-12):y+12,max(0,x-12):x+12]=-1; res[sg]=(mx,R2.max(),y,x)
    print(f'sign {sg:+d}: ncc {mx:.3f}  2nd {R2.max():.3f}  ratio {mx/max(R2.max(),1e-3):.2f}')
sg=max(res,key=lambda s:res[s][0]/max(res[s][1],1e-3)); mx,m2,y,x=res[sg]
r1,c1=(y+oy)*PX/rb,(x+ox)*PX/rb
# fine: 120 m template at full res
SA=cv2.GaussianBlur(hp(A,int(25/ra)),(0,0),0.7); SB=sg*cv2.GaussianBlur(hp(B,int(25/rb)),(0,0),0.7)
s=ra/rb; hf=int(80/ra); T2=SA[max(0,r0-hf):r0+hf,max(0,c0-hf):c0+hf]; oy2,ox2=r0-max(0,r0-hf),c0-max(0,c0-hf)
T2=cv2.resize(T2,None,fx=s,fy=s,interpolation=cv2.INTER_AREA).astype(np.float32)
w=int(30/rb); y0,x0=int(max(0,r1-w-oy2*s)),int(max(0,c1-w-ox2*s)); Sw=SB[y0:int(r1+w+T2.shape[0]),x0:int(c1+w+T2.shape[1])].astype(np.float32)
Rf=cv2.matchTemplate(Sw,T2,cv2.TM_CCOEFF_NORMED); _,mf,_,(xf,yf)=cv2.minMaxLoc(Rf)
r2,c2=y0+yf+oy2*s,x0+xf+ox2*s
ty,tx=unori(mb,int(round(r2)),int(round(c2)))
la0,lo0=rawgeo(idx[sf],ma,sy,sx); la1,lo1=rawgeo(idx[tf],mb,ty,tx)
print(f'chosen sign {sg:+d}; fine ncc {mf:.3f}; target raw strip row {ty} sample {tx} (abs line {mb["line0"]+ty})')
print(f'src geo {float(la0):.4f},{float(lo0):.4f}  tgt geo {float(la1):.4f},{float(lo1):.4f}  dN {(float(la1)-float(la0))*30.32:+.2f} km dE {(float(lo1)-float(lo0))*30.32:+.2f} km')
def chip(a,r,c,res,M):
    h=int(M/2/res); ch=np.full((2*h,2*h),np.nan,np.float32); ys,xs=max(0,r-h),max(0,c-h); ye,xe=min(a.shape[0],r+h),min(a.shape[1],c+h)
    if ye>ys and xe>xs: ch[ys-(r-h):ye-(r-h),xs-(c-h):xe-(c-h)]=a[ys:ye,xs:xe]
    t=cv2.resize(to8(ch,0.5,99.5),(300,300),interpolation=cv2.INTER_CUBIC); return cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
rows=[]
for M in (400,60):
    t1,t2=chip(A,r0,c0,ra,M),chip(B,int(r2),int(c2),rb,M)
    for t,l in ((t1,f'{sf} i{ma["inc"]:.0f} {M}m'),(t2,f'{tf} i{mb["inc"]:.0f} s{sg:+d}')): cv2.circle(t,(150,150),12,(0,0,255),1); cv2.putText(t,l,(3,14),0,0.42,(0,255,255),1)
    rows.append(np.hstack([t1,t2]))
cv2.imwrite(f'../out/soft/xneg_{sf}_{tf}_{sy}_{sx}.png',np.vstack(rows))
