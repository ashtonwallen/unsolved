"""Find Surveyor 6 in other frames by terrain-matching the area around it from M117501284LC (S6 at raw strip 2257,347)."""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
A,ma=load('M117501284LC','s6'); ra=idx['M117501284LC']['res']
r0=ma['line1']-1-(ma['line0']+2257); c0=347          # oriented coords of S6
src=hp(A,30)
out={}
for spec in sys.argv[1:]:
    fid,tag=spec.split(':'); B,mb=load(fid,tag); rb=idx[fid]['res']
    morning_t=idx[fid]['morning']; morning_s=idx['M117501284LC']['morning']
    s=ra/rb; Hh=260
    T=src[r0-Hh:r0+Hh, max(0,c0-Hh):c0+Hh]; offc=c0-max(0,c0-Hh)
    T=cv2.resize(T,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    T=cv2.GaussianBlur(T,(0,0),1.0)
    sign=-1 if morning_t!=morning_s else 1
    img=cv2.GaussianBlur(hp(B,30*s),(0,0),1.0)
    r=cv2.matchTemplate(img.astype(np.float32),(sign*T).astype(np.float32),cv2.TM_CCOEFF_NORMED)
    _,mx,_,loc=cv2.minMaxLoc(r); r2=r.copy(); x,y=loc; r2[max(0,y-60):y+60,max(0,x-60):x+60]=-1
    ry,rx=loc[1]+Hh*s, loc[0]+offc*s
    raw=to_raw(mb,ry,rx); raw=(raw[0]-mb['line0'],raw[1])
    print(f'{fid} sign {sign} ncc {mx:.3f} (2nd {r2.max():.3f}) S6 oriented ({ry:.0f},{rx:.0f}) raw strip {raw[0]:.0f},{raw[1]:.0f}')
    out[fid]=[int(raw[0]),int(raw[1])]
json.dump(out,open('../out/s6_raw_positions.json','w'))
