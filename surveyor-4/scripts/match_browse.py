import sys, json, glob, numpy as np
sys.path.insert(0,'scripts')
from PIL import Image
from feat import to8, match
import cv2
L=np.load('data/nac/L_b8.npy'); R=np.load('data/nac/R_b8.npy')
refs={'R':R,'Lf':L[:,::-1].copy()}
ref8={k:to8(v,hp=25) for k,v in refs.items()}
out={}
files=sys.argv[1:]
for f in files:
    a=np.array(Image.open(f)).astype(np.float32)
    a[a<=0]=np.nan
    a8=to8(a,hp=25*0.8)
    best=None
    for flip in [False,True]:
        aa=a8[:,::-1].copy() if flip else a8
        for k,r8 in ref8.items():
            T,n,_=match(aa,r8,ratio=0.8)
            if T is not None and (best is None or n>best[0]): best=(n,k,flip,T)
    if best:
        n,k,flip,T=best; sc=np.sqrt(abs(np.linalg.det(T[:,:2])))
        print(f.split('/')[-1],'inliers',n,'ref',k,'flip',flip,'scale',round(sc,3),'rot',round(np.degrees(np.arctan2(T[1,0],T[0,0])),1),'t',T[:,2].round(0))
        out[f]=dict(n=n,ref=k,flip=flip,T=T.tolist())
json.dump(out,open('data/browse_match.json','w'),indent=0)
