"""Peak brightness (3x3 mean / local median) of the brightest blob within 20 m of S6, A, B; and its percentile among
all local bright maxima in a 1 km box of the same image."""
import json, numpy as np, cv2
from softlib import *
P={'M1521794428LC':{'S6':(992,1447),'A':(5162,3843),'B':(6025,4168)},
   'M1376461005LC':{'S6':(1183,1385),'A':(5633,3752),'B':(6548,4063)},
   'M1463249421RC':{'S6':(1050,1433),'A':(5036,3658),'B':(5859,3957)}}
for fid,pts in P.items():
    I,m=load_raw(fid,'ab6'); res=m['res']; V=np.nan_to_num(I,nan=np.nanmedian(I))
    R=cv2.blur(V,(3,3))/np.maximum(cv2.medianBlur((V/V.max()*65535).astype(np.uint16),5).astype(np.float32)/65535*V.max()*0+cv2.blur(V,(61,61)),1e-6)
    out=[]
    for k,(y,x) in pts.items():
        w=int(20/res); sub=R[y-w:y+w,x-w:x+w]; pk=float(sub.max()); py,px=np.unravel_index(sub.argmax(),sub.shape)
        # population: local maxima in 1 km box around the object
        h=int(500/res); box=R[max(0,y-h):y+h,max(0,x-h):x+h]; mx=cv2.dilate(box,np.ones((9,9),np.uint8)); vals=box[(box==mx)&(box>1.05)]
        pct=(vals<pk).mean()*100; n_ge=(vals>=pk).sum(); area=(box.size*res*res/1e6)
        out.append(f'{k}: peak {pk:.2f} at {(px-w)*res:+.0f},{(py-w)*res:+.0f} m (raw dx,dy); brighter than {pct:.1f}% of bright spots; {n_ge/area:.0f} spots/km2 at least as bright')
    print(fid, f"inc {m['inc']:.0f}", *out, sep='\n  ')
