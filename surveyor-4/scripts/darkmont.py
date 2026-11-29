"""darkmont.py FID TAG VMAX [N=40] [extra filter expr]: montage of random dark spots (v<=VMAX, ann>=0.92, area<=30),
30 m tiles, with the strip's darkness value printed. -> ../out/soft/darkmont_{FID}.png"""
import sys, numpy as np, cv2
from softlib import *
fid,tag,VM=sys.argv[1],sys.argv[2],float(sys.argv[3]); N=int(sys.argv[4]) if len(sys.argv)>4 else 40
z=np.load(f'../out/soft/dark_{fid}_{tag}.npz'); A,m=load(fid,tag); res=float(z['res'])
s=np.where((z['v']<=VM)&(z['ann']>=0.92)&(z['area']<=30))[0]; rng=np.random.default_rng(1); s=rng.choice(s,min(N,len(s)),replace=False)
T=120; h=int(15/res); tiles=[]
for i in s:
    r,c=int(z['r'][i]),int(z['c'][i]); ch=A[r-h:r+h,c-h:c+h]; ch=np.nan_to_num(ch/np.nanmedian(A[max(0,r-60):r+60,c-60:c+60]),nan=1)
    t=cv2.cvtColor(cv2.resize(np.clip((ch-0.4)/1.2*255,0,255).astype(np.uint8),(T,T),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f"{z['v'][i]:.2f} {z['area'][i]:.0f}",(2,11),0,0.35,(0,255,255),1); tiles.append(t)
while len(tiles)%10: tiles.append(np.zeros((T,T,3),np.uint8))
cv2.imwrite(f'../out/soft/darkmont_{fid}.png',np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)]))
