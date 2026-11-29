import sys, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from PIL import Image
from feat import to8, match
def ld(f):
    a=np.array(Image.open(f)).astype(np.float32); a[a<=0]=np.nan; return a
M=ld(sys.argv[1]); m8=to8(M,hp=20)
H,W=M.shape
res={}
for f in sys.argv[2:]:
    a=ld(f); best=None
    for ds in [1,2]:
        b=cv2.resize(np.nan_to_num(a,nan=np.nanmedian(a)),None,fx=1/ds,fy=1/ds,interpolation=cv2.INTER_AREA)
        T,n,_=match(to8(b,hp=20/ds),m8,ratio=0.8,model='homography',thr=4)
        if T is not None and (best is None or n>best[0]):
            S=np.diag([ds,ds,1.0]); best=(n,T@S)
    if not best: print(f,'no match'); continue
    n,T=best
    h,w=a.shape; c=np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    pc=cv2.perspectiveTransform(c,T).reshape(-1,2)
    # overlap fraction with master
    poly=np.int32(pc); mask=np.zeros((H,W),np.uint8); cv2.fillPoly(mask,[poly],1)
    print(f.split('/')[-1],'inliers',n,'overlap_frac_of_master',round(mask.mean(),3),'corners',pc.round(0).tolist())
    res[f]=dict(n=n,T=T.tolist(),corners=pc.tolist())
json.dump(res,open(sys.argv[1].replace('.png','_matches.json'),'w'))
