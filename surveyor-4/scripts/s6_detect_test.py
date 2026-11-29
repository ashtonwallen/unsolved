"""Is Surveyor 6 the top thin-shadow hit in its own chips?"""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
def peaks(z,n=10,r=15,valid=None):
    z=z.copy()
    if valid is not None: z[~valid]=-99
    out=[]
    for _ in range(n):
        i=np.argmax(z); y,x=np.unravel_index(i,z.shape); out.append((float(z[y,x]),y,x)); z[max(0,y-r):y+r,max(0,x-r):x+r]=-99
    return out
for fid in sys.argv[1:]:
    I,m=load_raw(fid,'s6'); d=idx[fid]
    valid=np.isfinite(I); valid=cv2.erode(valid.astype(np.uint8),np.ones((61,61),np.uint8))>0
    for H in (2.0,3.0):
        Z,zs,zb,L=lander_score(I,d['res'],d['inc'],H=H,ang=d['ssaz']-180)
        pk=peaks(Z,8,max(15,L),valid)
        print(fid,'H',H,'L',L,[(round(s,1),y,x) for s,y,x in pk])
