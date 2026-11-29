"""Combine NAC L/R CDR into one array: [R flipped? | L ...] determined by edge match. Saves downsampled mosaic."""
import numpy as np, cv2, sys
sys.path.insert(0,'scripts'); from nac import nac_array, block
F=int(sys.argv[1]) if len(sys.argv)>1 else 8
L=nac_array('data/nac/M1537000357LC.IMG'); R=nac_array('data/nac/M1537000357RC.IMG')
Lb=block(L,F); Rb=block(R,F)
# overlap: L sample0 edge adjacent to R sample0 edge; row offset from 16x match: L row1000 ~ R row 971 -> R lags by ~29*16 lines
def norm(a): a=np.nan_to_num(a); a=a-cv2.GaussianBlur(a,(0,0),15); return (a/(a.std()+1e-6)).astype(np.float32)
strip=norm(Lb)[Lb.shape[0]//3:Lb.shape[0]//3+800, 1:int(200/F*8)//8+20]
res=cv2.matchTemplate(norm(Rb),strip,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(res)
dr=loc[1]-Lb.shape[0]//3; dc=loc[0]-1
print('match',mx,'R row offset',dr,'col',dc)
# mosaic: flip L horizontally so its sample0 is at right edge, then R starting at overlap
H=max(Lb.shape[0],Rb.shape[0])+abs(dr)
Wl=Lb.shape[1]
M=np.full((H,Wl+Rb.shape[1]),np.nan,np.float32)
off=max(0,-dr)
M[off:off+Lb.shape[0],:Wl]=Lb[:,::-1]
r0=off+(-dr) if dr<0 else off- dr
# R row k corresponds to L row k-dr
M[off-dr:off-dr+Rb.shape[0], Wl-1-dc: Wl-1-dc+Rb.shape[1]]=np.where(np.isnan(M[off-dr:off-dr+Rb.shape[0], Wl-1-dc: Wl-1-dc+Rb.shape[1]]),Rb,M[off-dr:off-dr+Rb.shape[0], Wl-1-dc: Wl-1-dc+Rb.shape[1]])
np.save(f'data/nac/mosaic_b{F}.npy',M)
meta=dict(F=F,off=off,dr=dr,dc=dc,Wl=Wl)
import json; json.dump(meta,open(f'data/nac/mosaic_b{F}.json','w'))
print(M.shape,meta)
