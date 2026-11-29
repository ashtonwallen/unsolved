"""Dark-spot measure for the mid-sun (20-60 deg) search: ratio of a ~2 m box mean to the ~40 m local median."""
import numpy as np, cv2
def ratio_map(V,res,box_m=2.0,med_m=40.0):
    V=np.nan_to_num(V.astype(np.float32),nan=float(np.nanmedian(V)))
    lo,hi=np.percentile(V[::7,::7],[0.1,99.9]); u=np.clip((V-lo)/(hi-lo)*255,0,255).astype(np.uint8)
    k=int(round(med_m/res))|1; M=cv2.medianBlur(u,min(k,255)).astype(np.float32)/255*(hi-lo)+lo
    b=max(2,int(round(box_m/res))); B=cv2.blur(V,(b,b))
    return B/np.maximum(M,1e-6*abs(hi)+1e-9)
def minima(R,res,thr,sep_m=5.0):
    k=max(3,int(round(sep_m/res))|1); mn=cv2.erode(R,np.ones((k,k),np.uint8))
    y,x=np.where((R==mn)&(R<thr)); return y,x,R[y,x]
def features(R,yy,xx,res,vv):
    """same per-spot features as darkscan.py: annulus 6-14 m median, dark area m2, brightest box within 6 m, texture 6-20 m"""
    ka=int(20/res); ys,xs=np.mgrid[-ka:ka+1,-ka:ka+1]; rr=np.hypot(ys,xs)*res; k8=int(8/res); k6=int(6/res)
    P=R[yy-ka:yy+ka+1,xx-ka:xx+ka+1]; an=float(np.median(P[(rr>=6)&(rr<=14)])); tx=float(np.std(np.clip(P[(rr>=6)&(rr<=20)],0.3,2.0)))
    W8=R[yy-k8:yy+k8+1,xx-k8:xx+k8+1]; lab=cv2.connectedComponents((W8<(1+vv)/2).astype(np.uint8))[1]
    area=float((lab==lab[k8,k8]).sum()*res**2); br=float(R[yy-k6:yy+k6+1,xx-k6:xx+k6+1].max())
    return an,area,br,tx
def polarity(R,yy,xx,res,morning):
    """sun-side minus anti-sun-side mean ratio in 2.5 m (N-S +-2 m) boxes 1.5-5 m from the dark minimum.
    Oriented images are north-up east-right; morning sun is in the east. >0: bright on the sun side (raised object),
    <0: bright on the far side (crater: lit far wall)."""
    a,b,hh=int(round(1.5/res)),int(round(5/res)),int(round(2/res))
    E=R[yy-hh:yy+hh+1,xx+a:xx+b+1].mean(); W=R[yy-hh:yy+hh+1,xx-b:xx-a+1].mean()
    return float(E-W) if morning else float(W-E)
