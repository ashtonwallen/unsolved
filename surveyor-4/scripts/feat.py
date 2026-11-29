import numpy as np, cv2
def to8(a, clip=(1,99.5), hp=None):
    a=np.nan_to_num(np.asarray(a,np.float32), nan=np.nanmedian(a))
    if hp: a=a-cv2.GaussianBlur(a,(0,0),hp)
    lo,hi=np.percentile(a,clip); return (np.clip((a-lo)/(hi-lo+1e-9),0,1)*255).astype(np.uint8)
def match(a8,b8,ratio=0.75,model='affine',nfeat=20000,thr=3.0,clahe=True):
    if clahe:
        c=cv2.createCLAHE(2.0,(8,8)); a8=c.apply(a8); b8=c.apply(b8)
    s=cv2.SIFT_create(nfeatures=nfeat)
    ka,da=s.detectAndCompute(a8,None); kb,db=s.detectAndCompute(b8,None)
    if da is None or db is None or len(ka)<4 or len(kb)<4: return None,0,None
    m=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64)).knnMatch(da,db,k=2)
    good=[x[0] for x in m if len(x)==2 and x[0].distance<ratio*x[1].distance]
    if len(good)<6: return None,len(good),None
    pa=np.float32([ka[g.queryIdx].pt for g in good]); pb=np.float32([kb[g.trainIdx].pt for g in good])
    if model=='homography': T,inl=cv2.findHomography(pa,pb,cv2.RANSAC,thr)
    else: T,inl=cv2.estimateAffine2D(pa,pb,method=cv2.RANSAC,ransacReprojThreshold=thr,maxIters=20000)
    n=int(inl.sum()) if inl is not None else 0
    return T,n,(pa[inl.ravel()==1],pb[inl.ravel()==1]) if inl is not None else None
