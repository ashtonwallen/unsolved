"""Session 8: montage of top albedo candidates (cands_{sign}.json) in the four aligned high/mid-sun images, with Surveyor 6
(exact position from M1463249421RC ell2 raw 6302/1433) as the first row. Usage: ball_mont.py SIGN SCALE N HALFM OUT"""
import sys, json, numpy as np, cv2
from xlib import *
SIGN,SC,N,H,OUT=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
LA0,LO0,KM,HALF=0.454,358.53,30.32,2300
S=setup('M1463249421RC','ell2'); r,c=orient_rc(S[1],6302,1433); la,lo=geo(S,np.array([r]),np.array([c]))
x6,y6=int(round(HALF+(lo[0]-LO0)*KM*1000)),int(round(HALF-(la[0]-LA0)*KM*1000)); print('S6 grid (y,x)',y6,x6)
IM=[('26 AM','M1463249421RC.npy'),('31 AM','M1376461005LC_reg.npy'),('35 PM','M1356497185RC_reg.npy'),('44 AM','M1521794428LC_reg.npy')]
I={k:np.load(f'../out/ball/{f}') for k,f in IM}; T=150
def tile(a,y,x,lab):
    ch=a[max(0,y-H):y+H+1,max(0,x-H):x+H+1]
    if ch.size==0 or np.isnan(ch).mean()>0.5: return np.zeros((T,T,3),np.uint8)
    m=np.nanmedian(ch); ch=np.nan_to_num(ch/m,nan=0); t=cv2.cvtColor(cv2.resize(np.clip((ch-0.6)/0.8*255,0,255).astype(np.uint8),(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,lab,(2,11),0,0.34,(0,255,255),1); return t
C=json.load(open(f'../out/ball/cands_{SIGN}.json'))[SC][:N]
rows=[np.hstack([tile(I[k],y6,x6,('S6 ' if j==0 else '')+k) for j,(k,_) in enumerate(IM)])]
for i,c in enumerate(C): rows.append(np.hstack([tile(I[k],c['y'],c['x'],(f"#{i} {c['score']} {c['dist_m']}m " if j==0 else '')+k) for j,(k,_) in enumerate(IM)]))
pairs=[np.hstack(rows[i:i+2]) if i+1<len(rows) else np.hstack([rows[i],np.zeros_like(rows[i])]) for i in range(0,len(rows),2)]
cv2.imwrite(f'../out/ball/{OUT}.png',np.vstack(pairs))
d6=[(int(np.hypot(c['y']-y6,c['x']-x6)),i) for i,c in enumerate(json.load(open(f'../out/ball/cands_{SIGN}.json'))[SC])]; print('candidates within 30 m of S6:',[t for t in d6 if t[0]<30])
