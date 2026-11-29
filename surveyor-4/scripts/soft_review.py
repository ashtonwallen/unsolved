"""soft_review.py FID FA [maxn] -> out/soft/review_FID_p*.png montages of peaks above the FA (false peaks/km2) threshold."""
import sys, json, numpy as np, cv2
from softlib import *
fid=sys.argv[1]; fa=sys.argv[2]; maxn=int(sys.argv[3]) if len(sys.argv)>3 else 48
o=json.load(open(f'../out/soft/{fid}_ell.json')); thr=o['thr'][fa]['thr']; L=o['L']
pk=[p for p in o['peaks'] if p[0]>=thr][:maxn]
I,m=load_raw(fid,'ell')
W=max(24,int(0.6*L)+12); tiles=[]
for i,(z,y,x,la,lo,zs,zb) in enumerate(pk):
    cx=x+L//2; c=np.full((2*W,2*W),np.nan,np.float32)
    y0,x0=y-W,cx-W; ys,xs=max(0,y0),max(0,x0); ye,xe=min(I.shape[0],y+W),min(I.shape[1],cx+W)
    c[ys-y0:ye-y0,xs-x0:xe-x0]=I[ys:ye,xs:xe]
    t=cv2.resize(to8(c,0.5,99.5),(200,200),interpolation=cv2.INTER_NEAREST); t=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
    cv2.putText(t,f'{i} z{z:.1f}',(2,12),0,0.4,(0,255,255),1)
    tiles.append(t)
pages=[tiles[k:k+24] for k in range(0,len(tiles),24)]
for pi,pg in enumerate(pages):
    while len(pg)<24: pg.append(np.zeros((200,200,3),np.uint8))
    cv2.imwrite(f'../out/soft/review_{fid}_p{pi}.png',np.vstack([np.hstack(pg[r*6:(r+1)*6]) for r in range(4)]))
print(fid,'thr',round(thr,2),'n',len(pk),'pages',len(pages),'chip half-width px',W)
