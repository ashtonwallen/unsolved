"""Detector hits + real-S6-template NCC near the two predicted S6 positions (geometry as-is: dN 0; M1316 too far north: dN +1.1 km).
usage: s6_zones.py FID TAG"""
import sys, json, numpy as np, cv2
from softlib import *
fid,tag=sys.argv[1],sys.argv[2]
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}; d=idx[fid]
I,m=load_raw(fid,tag); res,inc=m['res'],m['inc']
Z=np.full(I.shape,-9,np.float32); T=3000
for y0 in range(0,I.shape[0],T-300):
    y1=min(I.shape[0],y0+T); z,zs,zb,L=lander_score(I[y0:y1],res,inc,H=3.0); a=0 if y0==0 else 150; Z[y0+a:y1]=np.maximum(Z[y0+a:y1],z[a:])
Z[np.isnan(I)]=-9; Z[:,:20]=-9; Z[:,-60:]=-9
# real S6 template (raw orientation), log-ratio
f0,(ay,ax)=adapt_patch('81',res,inc); P=np.log(np.clip(f0,0.05,6)).astype(np.float32)
v=np.nan_to_num(I,nan=np.nanmedian(I)); Rl=np.log(np.maximum(v/np.maximum(cv2.GaussianBlur(v,(0,0),20),1e-4),0.05)).astype(np.float32)
N=cv2.matchTemplate(Rl,P,cv2.TM_CCOEFF_NORMED); NC=np.full(I.shape,-1,np.float32); ph,pw=P.shape; NC[ay:ay+N.shape[0],ax:ax+N.shape[1]]=N
mx=cv2.dilate(Z,np.ones((25,25),np.uint8)); pk=np.argwhere((Z==mx)&(Z>4.5))
S6=(0.4742,358.5725); rows=[]
for y,x in pk:
    la,lo=rawgeo(d,m,y,x); dn=(float(la)-S6[0])*30.32; de=(float(lo)-S6[1])*30.32
    nc=NC[max(0,y-3):y+4,max(0,x-3):x+4].max()
    rows.append((float(Z[y,x]),float(nc),int(y),int(x),dn,de))
rows.sort(key=lambda r:-(r[0]+10*r[1]))
for zone,c in (('as-is dN 0',0.0),('shifted dN +1.1',1.1)):
    sel=[r for r in rows if abs(r[4]-c)<0.45 and abs(r[5])<0.6][:8]
    print('==',zone); [print(f'  z {r[0]:5.1f} ncc {r[1]:.2f} y {r[2]} x {r[3]} dN {r[4]:+.2f} dE {r[5]:+.2f}') for r in sel]
print('== best overall by z+10*ncc'); [print(f'  z {r[0]:5.1f} ncc {r[1]:.2f} y {r[2]} x {r[3]} dN {r[4]:+.2f} dE {r[5]:+.2f}') for r in rows[:10]]
