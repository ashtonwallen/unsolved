"""v2 detectors: matched filters on the log residual of NAC vs a pre-crash LO image, normalized by local residual noise.
No NCC gating (that gating suppressed real changes in the v1 test)."""
import numpy as np, cv2
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s) if s>0 else a
PX=1.6
def clean_pre(pre,vraw,k=4.0):
    """remove LO film white specks: isolated bright points >k robust sigma above a 5x5 median."""
    p=np.asarray(pre,np.float32); m5=cv2.medianBlur(p,5); r=p-m5
    s=1.4826*np.median(np.abs(r[vraw]-np.median(r[vraw]))) if vraw.any() else 1
    spk=cv2.dilate((r>k*s).astype(np.uint8),np.ones((3,3),np.uint8))>0
    return np.where(spk,m5,p)
def mask(pre,vraw,er=15):
    v=vraw.copy(); lo,hi=np.percentile(pre[v],[0.5,99.5]); v&=(pre>lo)&(pre<hi)
    # veto film-edge data blocks / strong structured artifacts: local std far above the tile norm
    p=np.log(np.maximum(pre,1)).astype(np.float32); hp=p-G(p,4); ls=np.sqrt(G(hp*hp,8))
    v&=ls<4*np.median(ls[v]) if v.any() else v
    return cv2.erode(v.astype(np.uint8),np.ones((er,er),np.uint8))>0
def mstat(a,m,s):
    w=G(m,s)+1e-6; return G(a*m,s)/w, w
def resid(A,B,m,s):
    mx,_=mstat(B,m,s); my,_=mstat(A,m,s); vx=mstat(B*B,m,s)[0]-mx*mx; cxy=mstat(A*B,m,s)[0]-mx*my
    a=np.clip(cxy/np.maximum(vx,1e-8),0,3); return (A-(a*B+my-a*mx))*m
def lnorm(S,m,s=30):
    rms=np.sqrt(mstat(S*S,m,s)[0]); return S/np.maximum(rms,1e-9)*m
def templ(f,sig):
    t=G(np.log(np.maximum(f,0.03)).astype(np.float32),sig); t-=t.mean(); return t/np.sqrt((t*t).sum())
def crater_z(nac,pre,vraw,T,sa=0.8,sb=0.0):
    """returns z (NAC-new crater response), zb (pre's own crater response at same place)."""
    pre=clean_pre(pre,vraw); m=mask(pre,vraw)
    if m.mean()<0.05: return None,None
    mf=m.astype(np.float32)
    A=G(np.log(np.maximum(nac,1)),sa); B=G(np.log(np.maximum(pre,1)),sb)
    R=resid(A,B,mf,10); Bh=(B-mstat(B,mf,10)[0])*mf
    z=np.zeros_like(A); zb=np.zeros_like(A)
    for t in T:
        z=np.maximum(z,lnorm(cv2.filter2D(R,-1,t),mf)); zb=np.maximum(zb,lnorm(cv2.filter2D(Bh,-1,t),mf))
    return z,zb
def albedo_z(nac,pre,vraw,Ds=(10,20,40)):
    """signed z of disk-like log-residual blobs at the given diameters (max |z| over scales, sign kept)."""
    pre=clean_pre(pre,vraw); m=mask(pre,vraw,31)
    if m.mean()<0.05: return None
    mf=m.astype(np.float32)
    R=resid(np.log(np.maximum(nac,1)),np.log(np.maximum(pre,1)),mf,40)
    best=np.zeros_like(R)
    for D in Ds:
        s1=max(D/PX/2/1.6,1.0); S=(G(R,s1)-G(R,3*s1))*mf; z=lnorm(S,mf,max(40,6*s1))
        best=np.where(np.abs(z)>np.abs(best),z,best)
    return best
