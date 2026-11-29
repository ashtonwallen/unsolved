"""ctx.py out.png meters 'fid:tag:rawy:rawx' ... -> oriented (north up, east right) context chips at a common 0.5 m/px scale"""
import sys, numpy as np, cv2, json
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
out=sys.argv[1]; M=float(sys.argv[2]); tiles=[]
for s in sys.argv[3:]:
    fid,tag,y,x=s.split(':')[:4]; a,m=load(fid,tag); res=idx[fid]['res']
    # raw strip -> oriented
    if m['northup']: r,c=int(y),m['ns']-1-int(x)
    else: r,c=(m['line1']-m['line0'])-1-int(y),int(x)
    h=int(M/2/res); ch=np.full((2*h,2*h),np.nan,np.float32)
    ys,xs=max(0,r-h),max(0,c-h); ye,xe=min(a.shape[0],r+h),min(a.shape[1],c+h)
    ch[ys-(r-h):ye-(r-h),xs-(c-h):xe-(c-h)]=a[ys:ye,xs:xe]
    t=cv2.resize(to8(ch,0.5,99.5),(400,400),interpolation=cv2.INTER_AREA); t=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
    cv2.circle(t,(200,200),14,(0,0,255),1); cv2.putText(t,f'{fid} inc{idx[fid]["inc"]:.0f}',(3,14),0,0.45,(0,255,255),1)
    tiles.append(t)
cv2.imwrite(out,np.hstack(tiles))
