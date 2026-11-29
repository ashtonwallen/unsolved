"""Session 8: native-resolution (0.3 m) chips from M175286850LC (0.28 x 0.58 m, 43 deg AM) at selected grid positions, to look for
spacecraft debris (bright specks, fragments) in small fresh craters. Grid -> M175286850 index-grid via the fitted affine
(out/ball/affines.json), -> lat/lon -> native strip (xlib.inv, SCALE-corrected), then a +-15 m NCC refine against the
aligned 44 deg grid image. usage: ball_hires.py out 'label:y:x' ..."""
import sys, json, numpy as np, cv2
from xlib import *
LA0,LO0,KM,HALF=0.454,358.53,30.32,2300
OUT=sys.argv[1]; P=[(a.split(':')[0],int(a.split(':')[1]),int(a.split(':')[2])) for a in sys.argv[2:]]
A=np.vstack([np.array(json.load(open('../out/ball/affines.json'))['M175286850LC']),[0,0,1]]); Ai=np.linalg.inv(A)
S=setup('M175286850LC','ell2'); G44=np.load('../out/ball/M1521794428LC_reg.npy')
def cropr(S,r,c,half,step):
    A_,m,mj,d,ls=S; res=m['res']; hy,hx=int(half/ls)+2,int(half/res)+2; r,c=int(round(r)),int(round(c))
    if r-hy<0 or c-hx<0 or r+hy>=A_.shape[0] or c+hx>=A_.shape[1]: return None
    w=np.nan_to_num(A_[r-hy:r+hy+1,c-hx:c+hx+1].astype(np.float32),nan=0); n=int(round(2*half/step))+1
    return cv2.resize(w,(int(round(w.shape[1]*res/step)),int(round(w.shape[0]*ls/step))),interpolation=cv2.INTER_CUBIC)[:n,:n]
def lnorm(a,s=8):
    a=a.astype(np.float32); m=cv2.GaussianBlur(a,(0,0),s); v=cv2.GaussianBlur(a*a,(0,0),s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
T=300; rows=[]
for lab,y,x in P:
    xo,yo,_=Ai@np.array([x,y,1.0]); E,N=xo-HALF,HALF-yo; r,c=inv(S,np.array([LA0+N/1000/KM]),np.array([LO0+E/1000/KM])); r,c=r[0],c[0]
    W=cropr(S,r,c,60,1.0); ref=G44[y-40:y+41,x-40:x+41]
    if W is None or np.isnan(ref).mean()>0.2: print(lab,'not covered'); continue
    M=cv2.matchTemplate(lnorm(W),lnorm(np.nan_to_num(ref,nan=np.nanmedian(ref))),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(M); dy,dx=py-20,px-20
    r2,c2=r+dy/S[4],c+dx/S[1]['res']; Z=cropr(S,r2,c2,15,0.3)
    if Z is None: print(lab,'edge'); continue
    lo,hi=np.percentile(Z,[0.5,99.8]); u=(np.clip((Z-lo)/(hi-lo),0,1)*255).astype(np.uint8); u=cv2.cvtColor(cv2.resize(u,(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    g=G44[y-15:y+16,x-15:x+16]; lo,hi=np.nanpercentile(g,[0.5,99.8]); g=cv2.cvtColor(cv2.resize((np.clip((np.nan_to_num(g,nan=lo)-lo)/(hi-lo),0,1)*255).astype(np.uint8),(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    cv2.putText(u,f'{lab} 0.3 m (M175286850) ncc{mx:.2f}',(3,14),0,0.45,(0,255,255),1); cv2.putText(g,f'{lab} 44 AM 0.74 m, 30 m box',(3,14),0,0.45,(0,255,255),1)
    rows.append(np.hstack([g,u])); print(lab,'ncc',round(mx,2),'shift m',(dy,dx))
cv2.imwrite(f'../out/ball/{OUT}.png',np.vstack(rows) if len(rows)<6 else np.vstack([np.hstack(rows[i:i+2]) if i+1<len(rows) else np.hstack([rows[i],np.zeros_like(rows[i])]) for i in range(0,len(rows),2)]))
