"""Oriented (north-up, east-right) chips at lat/lon. usage: geo_chips.py OUT.png METERS 'fid:tag:lat:lon[:label]' ...
also prints raw strip row/sample for each."""
import sys, json, numpy as np, cv2
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
out,M=sys.argv[1],float(sys.argv[2]); tiles=[]; cache={}
def ori(m,y,x): return orient_rc(m,y,x)
def locate(d,m,la,lo):
    gy,gx=np.mgrid[0:m['line1']-m['line0']:40,0:m['ns']:40]; L,O=rawgeo(d,m,gy,gx); k=np.argmin((L-la)**2+(O-lo)**2)
    y,x=int(gy.ravel()[k]),int(gx.ravel()[k])
    gy,gx=np.mgrid[max(0,y-60):y+60,max(0,x-60):min(m['ns'],x+60)]; L,O=rawgeo(d,m,gy,gx); k=np.argmin((L-la)**2+(O-lo)**2)
    return int(gy.ravel()[k]),int(gx.ravel()[k])
for s in sys.argv[3:]:
    p=s.split(':'); fid,tag,la,lo=p[0],p[1],float(p[2]),float(p[3]); lab=p[4] if len(p)>4 else ''
    if (fid,tag) not in cache: cache[fid,tag]=load(fid,tag)
    A,m=cache[fid,tag]; d=idx[fid]
    if len(p)>5: y,x=int(p[5]),int(p[6])      # explicit raw strip row/sample
    else: y,x=locate(d,m,la,lo)
    r,c=ori(m,y,x); res=m['res']; h=int(M/2/res)
    ch=np.full((2*h,2*h),np.nan,np.float32); ys,xs=max(0,r-h),max(0,c-h); ye,xe=min(A.shape[0],r+h),min(A.shape[1],c+h)
    if ye>ys and xe>xs: ch[ys-(r-h):ye-(r-h),xs-(c-h):xe-(c-h)]=A[ys:ye,xs:xe]
    t=cv2.cvtColor(cv2.resize(to8(ch,0.5,99.7),(300,300),interpolation=cv2.INTER_CUBIC if M<100 else cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f"{fid[:11]} i{m['inc']:.0f} {'am' if m['morning'] else 'pm'} {res:.2f}",(3,13),0,0.4,(0,255,255),1); cv2.putText(t,lab,(3,293),0,0.4,(0,255,255),1)
    tiles.append(t); print(fid,tag,lab,'raw strip row',y,'sample',x)
cols=min(5,len(tiles))
while len(tiles)%cols: tiles.append(np.zeros((300,300,3),np.uint8))
cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))
