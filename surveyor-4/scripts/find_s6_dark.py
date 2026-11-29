"""find_s6_dark.py FID TAG rawline rawsample [radius_m=250]: darkest compact spots near a predicted S6 position,
40 m crops + 300 m context, with S6 in M117501284LC (81.6 deg, evening) context for comparison."""
import sys, numpy as np, cv2
from softlib import *; from darklib import *
fid,tag,yl,xs=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); RAD=float(sys.argv[5]) if len(sys.argv)>5 else 250
A,m=load(fid,tag); res=m['res']; r0,c0=orient_rc(m,yl-m['line0'],xs); R=ratio_map(A,res)
y,x,v=minima(R,res,0.9); d=np.hypot(y-r0,x-c0)*res; s=d<RAD; y,x,v,d=y[s],x[s],v[s],d[s]; o=np.argsort(v)[:8]
area=np.isfinite(A).sum()*res**2/1e6
def tile(I,r,c,half_m,res,T=200,lo=0.4,hi=1.6):
    h=int(half_m/res); ch=I[max(0,r-h):r+h,max(0,c-h):c+h]; ch=np.nan_to_num(ch/np.nanmedian(ch),nan=1)
    t=np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8); return cv2.cvtColor(cv2.resize(t,(T,T),interpolation=cv2.INTER_AREA if h*2>T else cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
rows=[]
for i,j in enumerate(o):
    dens=(minima(R,res,v[j]+1e-6)[2].size)/area; rl,cl=unorient_rc(m,y[j],x[j])
    print(f'#{i} oriented r{y[j]} c{x[j]} raw line {rl+m["line0"]} samp {cl}: ratio {v[j]:.2f}, {d[j]:.0f} m from prediction, {dens:.1f}/km2 as dark in chip')
    a=tile(A,y[j],x[j],20,res); b=tile(A,y[j],x[j],150,res,lo=0.6,hi=1.4); cv2.putText(a,f'#{i} {v[j]:.2f}',(3,14),0,0.45,(0,255,255),1); rows.append(np.hstack([a,b]))
B,mb=load('M117501284LC','s6'); rb,cb=orient_rc(mb,2257,347); ref=np.hstack([tile(B,rb,cb,20,mb['res'],lo=0.3,hi=3),tile(B,rb,cb,150,mb['res'],lo=0.3,hi=2.5)]); cv2.putText(ref,'S6 81.6 deg',(3,14),0,0.45,(0,255,255),1)
cv2.imwrite(f'../out/soft/s6dark_{fid}.png',np.vstack([ref]+rows))
