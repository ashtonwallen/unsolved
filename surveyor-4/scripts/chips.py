"""chips.py out.png W 'fid:tag:y:x[:label]' ... -> montage of raw-orientation chips (sun left), 4x upsampled"""
import sys, numpy as np, cv2
from softlib import *
out=sys.argv[1]; W=int(sys.argv[2]); tiles=[]; cache={}
for s in sys.argv[3:]:
    p=s.split(':'); fid,tag,y,x=p[0],p[1],int(p[2]),int(p[3]); lab=p[4] if len(p)>4 else ''
    if (fid,tag) not in cache: cache[(fid,tag)]=load_raw(fid,tag)[0]
    I=cache[(fid,tag)]; c=np.full((2*W,2*W),np.nan,np.float32)
    y0,x0=y-W,x-W; ys,xs=max(0,y0),max(0,x0); ye,xe=min(I.shape[0],y+W),min(I.shape[1],x+W)
    c[ys-y0:ye-y0,xs-x0:xe-x0]=I[ys:ye,xs:xe]
    t=cv2.resize(to8(c,0.5,99.5),(320,320),interpolation=cv2.INTER_NEAREST)
    t=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR); cv2.putText(t,(lab or f'{fid[:11]} {y},{x}')[:40],(3,14),0,0.42,(0,255,255),1)
    tiles.append(t)
n=len(tiles); cols=min(4,n); rows=(n+cols-1)//cols
while len(tiles)<rows*cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[r*cols:(r+1)*cols]) for r in range(rows)]))
