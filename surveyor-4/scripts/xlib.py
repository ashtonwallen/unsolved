"""shared helpers from crosscheck.py: frame setup, geometry inverse, 1 m crops, NCC prep"""

import sys, json, numpy as np, cv2
from softlib import *; from darklib import *
IDX={d['id']:d for d in json.load(open('../data/nac_index.json'))}
# true pixel-scale factors (across-track res, along-track line scale) fitted with fitscale.py (session 6)
SCALE={'M1363543947RC':(0.93,1.31),'M1508927725LC':(1.0,1.35),'M190608838LC':(1.075,1.225),'M190608838RC':(1.1,1.2),'M175286850LC':(0.675,1.025),'M175286850RC':(0.675,1.025)}
def setup(fid,tag):
    A,m=load(fid,tag); sx,sy=SCALE.get(fid,(1.0,1.0)); m=dict(m); m['res']=m['res']*sx; mj=json.load(open(f'../data/nac_soft/{fid}_{tag}.json')); d=IDX[fid]; ls=line_scale(d,mj)*sy; return A,m,mj,d,ls
def geo(S,r,c):
    A,m,mj,d,ls=S; rr,cc=unorient_rc(m,np.asarray(r,float),np.asarray(c,float)); la,lo=rawgeo(d,mj,rr,cc); return np.asarray(la,float),np.asarray(lo,float)
def inv(S,la,lo):
    A=S[0]; r=np.full(len(la),A.shape[0]/2); c=np.full(len(la),A.shape[1]/2)
    for _ in range(8):
        f0=geo(S,r,c); fr=geo(S,r+50,c); fc=geo(S,r,c+50)
        J=np.stack([np.stack([(fr[0]-f0[0])/50,(fc[0]-f0[0])/50],-1),np.stack([(fr[1]-f0[1])/50,(fc[1]-f0[1])/50],-1)],-2)
        dl=np.stack([la-f0[0],lo-f0[1]],-1); st=np.linalg.solve(J,dl[...,None])[...,0]; r+=st[:,0]; c+=st[:,1]
    return r,c
def crop1m(S,r,c,half):
    A,m,mj,d,ls=S; res=m['res']; hy,hx=int(half/ls)+2,int(half/res)+2; r,c=int(round(r)),int(round(c))
    if r-hy<0 or c-hx<0 or r+hy>=A.shape[0] or c+hx>=A.shape[1]: return None
    w=A[r-hy:r+hy+1,c-hx:c+hx+1]
    if not np.isfinite(w).mean()>0.98: return None
    w=np.nan_to_num(w,nan=float(np.nanmedian(w))).astype(np.float32); n=2*half+1
    return cv2.resize(w,(int(round(w.shape[1]*res)),int(round(w.shape[0]*ls))),interpolation=cv2.INTER_AREA)[:n,:n] if True else None
def prep(a): return np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(a,20),(0,0),0.8),0.05)),-0.25,0.25).astype(np.float32)
