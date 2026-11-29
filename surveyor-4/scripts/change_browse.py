"""Browse-level change detection: warp pre-crash LO2 browse frames into post-crash LO5 5114_H3 browse frame."""
import sys, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from PIL import Image
from feat import to8, match
def ld(f):
    a=np.array(Image.open(f)).astype(np.float32); a[a<=0]=np.nan; return a
post=ld('data/browse/5114_H3.png'); H,W=post.shape
geo=json.load(open('data/master_geo.json'))
p8=to8(post,hp=20)
def lnorm(a,s=25):
    m=cv2.GaussianBlur(a,(0,0),s); v=cv2.GaussianBlur(a*a,(0,0),s)-m*m
    return (a-m)/np.sqrt(np.maximum(v,1e-6))
stack=[]
for f in sys.argv[1:]:
    pre=ld(f)
    best=None
    for ds in [1,2]:
        b=cv2.resize(np.nan_to_num(pre,nan=np.nanmedian(pre)),None,fx=1/ds,fy=1/ds,interpolation=cv2.INTER_AREA)
        T,n,_=match(to8(b,hp=20/ds),p8,ratio=0.8,model='affine',thr=3)
        if T is not None and (best is None or n>best[0]): best=(n,T@np.diag([ds,ds,1.0]))
    n,T=best
    if n<40: print(f,'weak',n); continue
    valid=cv2.warpAffine(np.isfinite(pre).astype(np.uint8),T,(W,H),flags=cv2.INTER_NEAREST)
    w=cv2.warpAffine(np.nan_to_num(pre,nan=np.nanmedian(pre)),T,(W,H),flags=cv2.INTER_LINEAR)
    # dense refinement with optical flow on normalized images
    A=to8(lnorm(np.nan_to_num(post,nan=np.nanmedian(post))),clip=(1,99)); B=to8(lnorm(w),clip=(1,99))
    flow=cv2.optflow.createOptFlow_DeepFlow().calc(A,B,None) if hasattr(cv2,'optflow') else cv2.calcOpticalFlowFarneback(A,B,None,0.5,4,31,5,7,1.5,0)
    flow=cv2.GaussianBlur(flow,(0,0),15)
    gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    w2=cv2.remap(w,gx+flow[...,0],gy+flow[...,1],cv2.INTER_LINEAR)
    v2=cv2.remap(valid,gx+flow[...,0],gy+flow[...,1],cv2.INTER_NEAREST)
    v2=cv2.erode(v2,np.ones((31,31),np.uint8))
    print(f.split('/')[-1],'inliers',n,'valid frac',round(v2.mean(),3),'flow p95',np.percentile(np.hypot(*flow.transpose(2,0,1))[v2>0],95).round(1) if v2.any() else None)
    stack.append((f,w2,v2))
np.save('out/change_stack_pre.npy',np.array([s[1] for s in stack])); np.save('out/change_stack_valid.npy',np.array([s[2] for s in stack]))
json.dump([s[0] for s in stack],open('out/change_stack_files.json','w'))
