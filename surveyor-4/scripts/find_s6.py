"""Find Surveyor 6 in a strip with the thin-shadow detector; list top hits with lat/lon and distance to nominal S6.
usage: find_s6.py FID TAG [ntop=15] [H=3.0]"""
import sys, json, numpy as np, cv2
from softlib import *
fid,tag=sys.argv[1],sys.argv[2]; nt=int(sys.argv[3]) if len(sys.argv)>3 else 15; H=float(sys.argv[4]) if len(sys.argv)>4 else 3.0
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}; d=idx[fid]
I,m=load_raw(fid,tag); res,inc=m['res'],m['inc']
Z=np.full(I.shape,-9,np.float32)
T=3000
for y0 in range(0,I.shape[0],T-300):
    y1=min(I.shape[0],y0+T); z,zs,zb,L=lander_score(I[y0:y1],res,inc,H=H)
    a=0 if y0==0 else 150; Z[y0+a:y1]=np.maximum(Z[y0+a:y1],z[a:])
Z[np.isnan(I)]=-9; Z[:, :20]=-9; Z[:,-60:]=-9
mx=cv2.dilate(Z,np.ones((25,25),np.uint8)); pk=np.argwhere((Z==mx)&(Z>4))
v=Z[pk[:,0],pk[:,1]]; o=np.argsort(-v)[:nt]
S6=(0.4742,358.5725); out=[]
for k in o:
    y,x=pk[k]; la,lo=rawgeo(d,m,y,x); dn=(la-S6[0])*30.32; de=(lo-S6[1])*30.32
    out.append((float(v[k]),int(y),int(x),float(la),float(lo)))
    print(f'z {v[k]:5.1f} y {y:5d} x {x:4d}  lat {float(la):.4f} lon {float(lo):.4f}  dN {dn:+.2f} km dE {de:+.2f} km')
json.dump(out,open(f'../out/soft/finds6_{fid}_{tag}.json','w'))
# montage
tiles=[]
for z,y,x,la,lo in out:
    h=int(25/res); ch=np.full((2*h,2*h),np.nan,np.float32); ys,xs=max(0,y-h),max(0,x-h); ye,xe=min(I.shape[0],y+h),min(I.shape[1],x+h)
    ch[ys-(y-h):ye-(y-h),xs-(x-h):xe-(x-h)]=I[ys:ye,xs:xe]
    t=cv2.cvtColor(cv2.resize(to8(ch,0.5,99.8),(200,200),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f'{z:.1f} {y},{x}',(2,12),0,0.38,(0,255,255),1); tiles.append(t)
while len(tiles)%5: tiles.append(np.zeros((200,200,3),np.uint8))
cv2.imwrite(f'../out/soft/finds6_{fid}_{tag}.png',np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))
