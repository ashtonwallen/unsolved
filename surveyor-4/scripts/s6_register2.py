"""Register S6 neighborhood using lighting-invariant contrast energy (|log ratio| blurred)."""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
def energy(a,res,s_m=3.0):
    R=np.log(np.clip(hp(a,int(25/res)),0.05,None)); return cv2.GaussianBlur(np.abs(R),(0,0),s_m/res)
A,ma=load('M117501284LC','s6'); ra=idx['M117501284LC']['res']
r0=ma['line1']-1-(ma['line0']+2257); c0=347
EA=energy(A,ra)
out={}
for spec in sys.argv[1:]:
    fid,tag=spec.split(':'); B,mb=load(fid,tag); rb=idx[fid]['res']
    EB=energy(B,rb)
    for Hm in (150,250):
        Hh=int(Hm/ra); y0=r0-Hh; x0=max(0,c0-Hh)
        T=EA[y0:r0+Hh, x0:c0+Hh]; s=ra/rb
        T=cv2.resize(T,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        r=cv2.matchTemplate(EB.astype(np.float32),T.astype(np.float32),cv2.TM_CCOEFF_NORMED)
        _,mx,_,loc=cv2.minMaxLoc(r); x,y=loc; r2=r.copy(); r2[max(0,y-80):y+80,max(0,x-80):x+80]=-1
        ry,rx=y+(r0-y0)*s, x+(c0-x0)*s
        raw=to_raw(mb,ry,rx); raw=(int(raw[0]-mb['line0']),int(raw[1]))
        print(f'{fid} win {Hm}m ncc {mx:.3f} 2nd {r2.max():.3f} -> raw strip {raw}')
    out[fid]=raw
json.dump(out,open('../out/s6_raw_positions.json','w'))
