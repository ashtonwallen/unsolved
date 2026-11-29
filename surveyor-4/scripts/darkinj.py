"""darkinj.py TFID TTAG SRCFID SRCTAG srcrow srccol [N=300]: inject the real Surveyor 6 (ratio chip, 4-8 m taper,
resampled to the target resolution) at N random usable spots inside the padded ellipse of the target strip, and
measure the darkscan features at the injected spot. -> ../out/soft/darkinj_{TFID}.npz (v, ann, area, br, tex; NaN if lost)"""
import sys, json, re, os, urllib.request, numpy as np, cv2
from matplotlib.path import Path
from softlib import *; from darklib import *
exec(open('soft_fetch2.py').read().split('def label')[0].split('from softlib import rawgeo')[1])
tf,tt,sf,st,sy,sx=sys.argv[1:7]; N=int(sys.argv[7]) if len(sys.argv)>7 else 300
B,mb=load(sf,st); rs,cs=orient_rc(mb,int(sy),int(sx)); rb=mb['res']
med=np.nanmedian(B[rs-int(40/rb):rs+int(40/rb),cs-int(40/rb):cs+int(40/rb)])
# locate the dark minimum near the given S6 position to centre the chip
Rb=ratio_map(B[rs-80:rs+80,cs-80:cs+80],rb); k=int(4/rb); sub=Rb[80-k:80+k,80-k:80+k]; dy,dx=np.unravel_index(np.argmin(sub),sub.shape); rs+=dy-k; cs+=dx-k
h=int(10/rb); chip=B[rs-h:rs+h+1,cs-h:cs+h+1]/med
A,m=load(tf,tt); res=m['res']; d=IDX[tf]; mj=json.load(open(f'../data/nac_soft/{tf}_{tt}.json'))
f=rb/res; chip=cv2.resize(chip.astype(np.float32),None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)
n=chip.shape[0]; yy,xx=np.mgrid[:n,:n]; rr=np.hypot(yy-(n-1)/2,xx-(n-1)/2)*res; w=np.clip((8-rr)/4,0,1); w=0.5-0.5*np.cos(np.pi*w); F=1+(chip-1)*w
H,W=A.shape; rng=np.random.default_rng(7); out=[]; hw=int(60/res); tries=0
while len(out)<N and tries<50*N:
    tries+=1; r=int(rng.integers(hw,H-hw)); c=int(rng.integers(hw,W-hw))
    rr_,cc_=unorient_rc(m,r,c); la,lo=rawgeo(d,mj,np.asarray([rr_]),np.asarray([cc_])); p=np.c_[la,lo]
    if not (E1.contains_points(p)[0] or E2.contains_points(p)[0]): continue
    S=A[r-hw:r+hw+1,c-hw:c+hw+1].copy()
    if not (np.isfinite(S).all() and (S>0).all()): continue
    S[hw-n//2:hw-n//2+n,hw-n//2:hw-n//2+n]*=F
    R=ratio_map(S,res); k3=int(3/res)+1; sub=R[hw-k3:hw+k3+1,hw-k3:hw+k3+1]; dy,dx=np.unravel_index(np.argmin(sub),sub.shape)
    y1,x1=hw-k3+dy,hw-k3+dx; v=float(R[y1,x1])
    # must be a local minimum at the darkscan separation
    kk=max(3,int(round(5/res))|1); ismin=v<=cv2.erode(R,np.ones((kk,kk),np.uint8))[y1,x1]+1e-9
    out.append((v,*features(R,y1,x1,res,v)) if ismin else (np.nan,)*5)
o=np.array(out); np.savez(f'../out/soft/darkinj_{tf}.npz',v=o[:,0],ann=o[:,1],area=o[:,2],br=o[:,3],tex=o[:,4])
print(f'{tf}: {len(o)} injections of S6 from {sf} ({rb} -> {res} m); median injected ratio {np.nanmedian(o[:,0]):.3f}; quartiles br {np.nanpercentile(o[:,3],[25,50,75]).round(3)} tex {np.nanpercentile(o[:,4],[25,50,75]).round(3)}')
