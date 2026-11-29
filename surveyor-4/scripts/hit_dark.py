"""Darkest compact spot (3x3 mean / local median) within 8 m, and how common spots that dark are (per km2) nearby."""
import numpy as np, cv2
from softlib import *
exec(open('hit_zoom.py').read().split("LAB=")[0])
for name,cells in ROWS.items():
    s=[]
    for c in cells[1:]:
        if c is None: continue
        I,m=load_raw(c[0],c[1]); V=np.nan_to_num(I,nan=np.nanmedian(I)); y,x=c[2],c[3]; y0,x0=max(0,y-700),max(0,x-700)
        S=V[y0:y+700,x0:x+700]; R=cv2.blur(S,(3,3))/np.maximum(cv2.medianBlur(np.clip(S/S.max()*255,0,255).astype(np.uint8),61).astype(np.float32)/255*S.max(),1e-6)
        k=int(8/m['res']); yy,xx=y-y0,x-x0; mn=float(R[yy-k:yy+k,xx-k:xx+k].min())
        mnf=cv2.erode(R,np.ones((9,9),np.uint8)); vals=R[(R==mnf)&(R<0.95)]; dens=(vals<=mn).sum()/(R.size*m['res']**2/1e6)
        s.append(f"{m['inc']:.0f} deg: darkest {mn:.2f} ({dens:.0f}/km2 as dark)")
    print(name.ljust(12),' | '.join(s))
