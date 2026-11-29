"""Session 8: which downloaded NAC strips cover the 2 km circle around the S6-tied ballistic-impact estimate."""
import glob, os, numpy as np
from xlib import *
LA0,LO0,R=0.454,358.53,2.0; K=30.32  # km per degree
g=np.arange(-R,R+1e-9,0.1); X,Y=np.meshgrid(g,g); s=np.hypot(X,Y)<=R; la=LA0+Y[s]/K; lo=LO0+X[s]/K
print('grid pts',s.sum())
for f in sorted(glob.glob('../data/nac_soft/*.npy')):
    b=os.path.basename(f)[:-4]; fid,tag=b.split('_',1)
    try: S=setup(fid,tag); r,c=inv(S,la,lo)
    except Exception: continue
    A=S[0]; ins=(r>=0)&(c>=0)&(r<A.shape[0])&(c<A.shape[1]); 
    if ins.mean()>0.02: print(f'{fid:15s} {tag:5s} res {S[1]["res"]:.2f} inc {S[1].get("inc")} covers {ins.mean():.0%}')
