"""Session 8: resample NAC strips onto a common 1 m local grid (x east, y north) centred on the S6-tied ballistic-impact
estimate (0.454 N, 358.53 E), +-HALF m. Pixel positions from the index geometry via xlib.inv on a 50 m lattice,
bilinearly interpolated. Saves out/ball/{FID}.npy (float32, NaN outside). Relative offsets are fixed later (ball_reg.py)."""
import sys, os, numpy as np, cv2
from xlib import *
LA0,LO0=0.454,358.53; KM=30.32; HALF=2300; ST=50
os.makedirs('../out/ball',exist_ok=True)
IMGS=[tuple(a.split(':')) for a in sys.argv[1:]] or [('M1463249421RC','ell2'),('M1376461005LC','ell2'),('M1356497185RC','ell2'),('M1521794428LC','ell2'),('M190608838LC','ell2'),('M152885739LC','s6w')]
g=np.arange(-HALF,HALF+1,ST,dtype=float); X,Y=np.meshgrid(g,g); la=LA0+Y.ravel()/1000/KM; lo=LO0+X.ravel()/1000/KM
n=2*HALF+1
for fid,tag in IMGS:
    S=setup(fid,tag); A=S[0].astype(np.float32); r,c=inv(S,la,lo); r=r.reshape(X.shape); c=c.reshape(X.shape)
    # rows of the output are y north-up: flip so output row 0 = north
    R=cv2.resize(r[::-1].astype(np.float32),(n,n),interpolation=cv2.INTER_LINEAR); C=cv2.resize(c[::-1].astype(np.float32),(n,n),interpolation=cv2.INTER_LINEAR)
    O=cv2.remap(np.nan_to_num(A,nan=0),C,R,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0); O[O<=0]=np.nan
    np.save(f'../out/ball/{fid}.npy',O); print(fid,tag,'valid',f'{np.isfinite(O).mean():.0%}')
