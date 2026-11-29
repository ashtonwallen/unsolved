"""Per-tile score maps for the two high-res detectors, identical to detect2.py and detect_albedo.py."""
import numpy as np, cv2
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def ln(a,s=15):
    m=G(a,s); v=G(a*a,s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
def dip(a,s): return -cv2.Sobel(G(a,s),cv2.CV_32F,1,0,ksize=3)
def lncc(a,b,m,s):
    w=G(m,s)+1e-6; ma=G(a*m,s)/w; mb=G(b*m,s)/w
    va=G(a*a*m,s)/w-ma*ma; vb=G(b*b*m,s)/w-mb*mb; c=G(a*b*m,s)/w-ma*mb
    return c/np.sqrt(np.maximum(va*vb,1e-6))
def crater_score(nac,pre,vraw):
    """max over scales of detect2 score map (threshold used in search: 1.2; all hits above it were reviewed)."""
    v=vraw.copy(); lo,hi=np.percentile(pre[v],[0.5,99.5]); v&=(pre>lo)&(pre<hi)
    v=cv2.erode(v.astype(np.uint8),np.ones((21,21),np.uint8))>0
    if v.mean()<0.05: return None
    A=ln(G(nac,1.3)); B=ln(pre); r=lncc(A,B,v.astype(np.float32),12)
    out=np.zeros_like(nac)
    for s in [1.5,3.0]:
        dn=dip(A,s); dp=dip(B,s); dn/=np.percentile(np.abs(dn[v]),99); dp/=np.percentile(np.abs(dp[v]),99)
        out=np.maximum(out,(dn-np.maximum(dp,0))*(r>0.55)*v)
    return out
def albedo_score(nac,pre,vraw):
    """signed z map of detect_albedo (search listed |z|>4.5, reviewed top 24 = |z|>~9)."""
    v=vraw.copy()
    if v.sum()<20000: return None
    lo,hi=np.percentile(pre[v],[0.5,99.5]); v&=(pre>lo)&(pre<hi)
    v=cv2.erode(v.astype(np.uint8),np.ones((41,41),np.uint8))>0
    if v.sum()<5000: return None
    m=v.astype(np.float32); ln_n=np.log(np.maximum(nac,1)); ln_p=np.log(np.maximum(pre,1))
    s=30; w=G(m,s)+1e-6
    mx=G(ln_p*m,s)/w; my=G(ln_n*m,s)/w; vx=G(ln_p**2*m,s)/w-mx*mx; cxy=G(ln_p*ln_n*m,s)/w-mx*my
    a=cxy/np.maximum(vx,1e-6); r=(ln_n-(a*ln_p+my-a*mx))*m
    bp=G(r,3)-G(r,20); z=bp/np.std(bp[v])*v
    ncc=lncc(G(nac,1.5),pre,m,15)
    return z*(ncc>0.6)
