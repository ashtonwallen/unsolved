"""Medium-res change detection: post-crash LO5 5114_H3 (binned ~5 m) vs three pre-crash M frames."""
import sys, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from lo_io import bin_lo
from feat import to8, match
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def ln(a,s=20):
    m=G(a,s); v=G(a*a,s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
post=np.load('out/mres_post.npy'); H,W=post.shape

pv=(post>np.percentile(post,0.5))&(post<np.percentile(post,99.8))
p8=to8(ln(post),clip=(1,99))
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
res={}
for pid in ['2121_M','1124_M','3095_M']:
    best=None
    for f in [2,3]:
        a=bin_lo(f'data/lo/FRAME_{pid}.IMG',f)[::-1].copy(); a[a<=0]=np.nan; a=np.nan_to_num(a,nan=np.nanmedian(a))
        T,n,_=match(to8(ln(a),clip=(1,99)),p8,ratio=0.8,thr=3)
        print(pid,'bin',f,'inliers',n,flush=True)
        if T is not None and (best is None or n>best[0]): best=(n,T,a,f)
    n,T,a,f=best
    va=((a>np.percentile(a,0.5))&(a<np.percentile(a,99.8))).astype(np.uint8)
    w=cv2.warpAffine(a,T,(W,H)); v=cv2.warpAffine(va,T,(W,H),flags=cv2.INTER_NEAREST)
    fl=dis.calc(p8,to8(ln(w),clip=(1,99)),None); fl=G(fl,8)
    gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    w=cv2.remap(w,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR); v=cv2.remap(v,gx+fl[...,0],gy+fl[...,1],cv2.INTER_NEAREST)
    v=cv2.erode(v,np.ones((15,15),np.uint8))
    m=(v>0)&pv
    print(pid,'scale',round(float(np.sqrt(abs(np.linalg.det(T[:,:2])))),3),'valid',round(m.mean(),3),'flow p95',round(float(np.percentile(np.hypot(fl[...,0],fl[...,1])[m],95)),1),flush=True)
    np.save(f'out/mres_{pid}.npy',w); np.save(f'out/mres_{pid}_v.npy',m)

