"""darkscan.py FID [TAG=ell2] [THR=0.85]: compact dark spots in a mid-sun NAC strip.
Per local minimum of the 2 m / 40 m ratio map: ratio v, annulus (6-14 m) median ratio, dark area (R < (1+v)/2
within 8 m, m2), brightest 2 m box within 6 m, texture (std of ratio 6-20 m), corrected lat/lon, inside 3-sigma / padded union ellipse.
-> ../out/soft/dark_{FID}_{TAG}.npz"""
import sys, json, re, os, urllib.request, numpy as np, cv2
from matplotlib.path import Path
from softlib import *; from darklib import *
exec(open('soft_fetch2.py').read().split('def label')[0].split('from softlib import rawgeo')[1].replace("'../data/nac_index.json'","'../data/nac_index.json'"))
E3=[ellipse(0.414,358.352,6.0,4.5),ellipse(0.43,358.38,6.0,4.5)]
fid=sys.argv[1]; tag=sys.argv[2] if len(sys.argv)>2 else 'ell2'; THR=float(sys.argv[3]) if len(sys.argv)>3 else 0.85
A,m=load(fid,tag); res=m['res']; d=IDX[fid]; mj=json.load(open(f'../data/nac_soft/{fid}_{tag}.json'))
H,W=A.shape; CH=4000; OV=int(60/res); out=[]
ka=int(20/res); ys,xs=np.mgrid[-ka:ka+1,-ka:ka+1]; rr=np.hypot(ys,xs)*res; ann=(rr>=6)&(rr<=14); ann2=(rr>=6)&(rr<=20); k8=int(8/res); k6=int(6/res)
for y0 in range(0,H,CH):
    a0=max(0,y0-OV); a1=min(H,y0+CH+OV); S=A[a0:a1]; R=ratio_map(S,res)
    valid=np.isfinite(S)&(S>0)
    y,x,v=minima(R,res,THR)
    keep=(y+a0>=y0)&(y+a0<min(H,y0+CH))&(y>=ka)&(y<R.shape[0]-ka)&(x>=ka)&(x<W-ka)
    for yy,xx,vv in zip(y[keep],x[keep],v[keep]):
        if not valid[yy-k8:yy+k8,xx-k8:xx+k8].all(): continue
        P=R[yy-ka:yy+ka+1,xx-ka:xx+ka+1]; an=float(np.median(P[ann])); tx=float(np.std(np.clip(P[ann2],0.3,2.0)))
        W8=R[yy-k8:yy+k8+1,xx-k8:xx+k8+1]; lab=cv2.connectedComponents((W8<(1+vv)/2).astype(np.uint8))[1]
        area=float((lab==lab[k8,k8]).sum()*res**2); br=float(R[yy-k6:yy+k6+1,xx-k6:xx+k6+1].max())
        out.append((yy+a0,xx,vv,an,area,br,tx))
    print(f'rows {y0}-{min(H,y0+CH)}: {len(out)} spots so far',flush=True)
o=np.array(out,dtype=np.float64)
rr_,cc_=unorient_rc(m,o[:,0].astype(int),o[:,1].astype(int)); la,lo=rawgeo(d,mj,np.asarray(rr_),np.asarray(cc_)); pts=np.c_[la,lo]
in3=E3[0].contains_points(pts)|E3[1].contains_points(pts); inp=E1.contains_points(pts)|E2.contains_points(pts)
# usable area (valid pixels inside padded / 3-sigma ellipse), sampled
gy,gx=np.mgrid[0:H:25,0:W:25]; rg,cg=unorient_rc(m,gy,gx); gla,glo=rawgeo(d,mj,np.asarray(rg),np.asarray(cg)); gp=np.c_[gla.ravel(),glo.ravel()]
gv=(np.isfinite(A[gy,gx])&(A[gy,gx]>0)).ravel(); g3=E3[0].contains_points(gp)|E3[1].contains_points(gp)
a3=(gv&g3).sum()*625*res**2/1e6; ap=(gv&(E1.contains_points(gp)|E2.contains_points(gp))).sum()*625*res**2/1e6
np.savez(f'../out/soft/dark_{fid}_{tag}.npz',r=o[:,0],c=o[:,1],v=o[:,2],ann=o[:,3],area=o[:,4],br=o[:,5],tex=o[:,6],lat=la,lon=lo,in3=in3,inp=inp,a3=a3,ap=ap,res=res,inc=m['inc'])
print(f'{fid}: {len(o)} spots < {THR}; in 3-sigma {in3.sum()}; usable area 3-sigma {a3:.1f} km2, padded {ap:.1f} km2')
