"""Shared helpers for the soft-landing (intact lander) search."""
import json, numpy as np, cv2
import os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','nac_soft')
_FLIGHT=None
def is_mx(fid):
    """True for -X (reversed-yaw) frames. Their image lines run opposite to what the index footprint + NORTH_AZIMUTH
    imply (verified Nov 19 2026: Surveyor 6 found in M131657295LC at the line-reflected position, context matches)."""
    global _FLIGHT
    if _FLIGHT is None:
        _FLIGHT={d['id']:d.get('flight') for d in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','nac_index.json')))}
    return _FLIGHT.get(fid)=='-X'
def load(fid,tag='ell'):
    """Return strip as float32 I/F, oriented north-up east-right, and meta (m['mx'] = -X frame)."""
    a=np.load(f'{D}/{fid}_{tag}.npy'); m=json.load(open(f'{D}/{fid}_{tag}.json'))
    a=a.astype(np.float32)*m['scale']
    a[a<-1]=np.nan
    a=np.fliplr(a) if m['northup'] else np.flipud(a)
    m['mx']=is_mx(fid)
    if m['mx']: a=a[::-1]
    return np.ascontiguousarray(a),m
def orient_rc(m,y,x):
    """raw strip (row, sample) -> oriented (row, col) consistent with load()"""
    n=m['line1']-m['line0']
    r,c=(y,m['ns']-1-x) if m['northup'] else (n-1-y,x)
    if m.get('mx'): r=n-1-r
    return r,c
def unorient_rc(m,r,c):
    n=m['line1']-m['line0']
    if m.get('mx'): r=n-1-r
    return (r,m['ns']-1-c) if m['northup'] else (n-1-r,c)
def to_raw(m,r,c):
    """oriented (row,col) -> raw (line,sample)"""
    if m['northup']: return m['line0']+r, m['ns']-1-c
    return m['line1']-1-r, c
def hp(a,s=20):
    """ratio to local mean (removes albedo/slope trends), nan-safe"""
    v=np.nan_to_num(a,nan=np.nanmedian(a)); mu=cv2.GaussianBlur(v,(0,0),s)
    return v/np.maximum(mu,1e-4)
def to8(a,lo=1,hi=99):
    p1,p2=np.nanpercentile(a,[lo,hi]); return np.clip((np.nan_to_num(a,nan=p1)-p1)/(p2-p1)*255,0,255).astype(np.uint8)
def load_raw(fid,tag='ell'):
    """Raw orientation (sun at left, shadows toward +sample), I/F float32, nan for invalid."""
    a=np.load(f'{D}/{fid}_{tag}.npy'); m=json.load(open(f'{D}/{fid}_{tag}.json'))
    a=a.astype(np.float32)*m['scale']; a[a<-1]=np.nan
    return a,m
def lander_score(I,res,inc,H=3.0,ang=0.0,wl=None,core=True):
    """Thin-shadow detector. Raw orientation: shadow runs toward +x (rotated by ang deg, + = clockwise).
    Returns z (combined), zs (shadow), zb (bright core), L (px)."""
    L=max(3,int(round(H*np.tan(np.radians(inc))/res)))
    if wl is None: wl=max(1,int(round(1.0/res)))
    g=max(1,int(round(0.5/res)))   # gap between line and flanks
    wf=max(2,wl)
    v=np.nan_to_num(I,nan=np.nanmedian(I)).astype(np.float32)
    R=v/np.maximum(cv2.GaussianBlur(v,(0,0),max(8,L)),1e-4)
    R=np.log(np.maximum(R,0.05))
    def seg(dy0,dy1):   # mean of R over rows [dy0,dy1) relative to center, x in [1,L] after the core
        k=np.zeros((2*(wl+g+wf)+3, 2*L+3),np.float32); cy=k.shape[0]//2; cx=k.shape[1]//2
        k[cy+dy0:cy+dy1, cx+1:cx+1+L]=1; k/=k.sum()
        if ang:
            M=cv2.getRotationMatrix2D((cx,cy),-ang,1.0); k=cv2.warpAffine(k,M,k.shape[::-1]); k/=k.sum()
        return cv2.filter2D(R,-1,k,borderType=cv2.BORDER_REFLECT)
    h=wl//2
    line=seg(-h,-h+wl); up=seg(-h-g-wf,-h-g); dn=seg(-h+wl+g,-h+wl+g+wf)
    S=np.minimum(up,dn)-line                      # both flanks brighter than the line
    def z(X,s):
        mu=cv2.GaussianBlur(X,(0,0),s); sd=np.sqrt(np.maximum(cv2.GaussianBlur((X-mu)**2,(0,0),s),1e-8)); return (X-mu)/sd
    zs=z(S,4*L if L>10 else 40)
    if not core: return zs,zs,None,L
    Bc=cv2.dilate(R,np.ones((max(1,wl),max(1,wl)),np.uint8))  # brightest near core
    zb=z(Bc,40)
    return zs+0.5*np.clip(zb,0,None),zs,zb,L

# ---- geometry: raw strip (row, sample) -> lat, lon via bilinear corners (index corners are 0.01 deg precision) ----
def corners_raw(d,m):
    c=np.array(d['corners']); top=c[np.argsort(-c[:,0])[:2]]; bot=c[np.argsort(c[:,0])[:2]]
    NE,NW=top[np.argsort(-top[:,1])]; SE,SW=bot[np.argsort(-bot[:,1])]
    if m['northup']: return dict(l0s0=NE,l0sN=NW,lNs0=SE,lNsN=SW)
    return dict(l0s0=SW,l0sN=SE,lNs0=NW,lNsN=NE)
def rawgeo(d,m,row,col):
    k=corners_raw(d,m); u=(m['line0']+np.asarray(row))/m['nl']; v=np.asarray(col)/m['ns']
    if d.get('flight')=='-X': u=1-u      # -X frames: lines run opposite to the index assumption
    u=np.asarray(u)[...,None]; v=np.asarray(v)[...,None]
    p=(1-u)*(1-v)*k['l0s0']+(1-u)*v*k['l0sN']+u*(1-v)*k['lNs0']+u*v*k['lNsN']
    return p[...,0],p[...,1]

# ---- Surveyor model, calibrated on S6: core 1.5 m, ratio ~3.5 at 81.6 deg and ~1.3 at 63 deg; shadow H 2.7 m, 1.2 m wide ----
def core_ratio(inc):
    t=np.clip((inc-63)/(81.6-63),-0.5,1.3); return float(np.exp(np.log(1.3)+t*(np.log(3.5)-np.log(1.3))))
def lander_model(res,inc,ang=0.0,H=2.7,ss=0.1):
    L=H*np.tan(np.radians(min(inc,87)))
    n=int(np.ceil((L+4)/ss)); h=int(np.ceil(3/ss))
    f=np.ones((2*h+1,n+int(3/ss)),np.float32); cx=int(2/ss); cy=h
    cw=int(round(0.8/ss)); sw=int(round(0.7/ss))
    sx0=cx+cw; sx1=sx0+int(L/ss); mid=sx0+int(0.45*L/ss)
    f[cy-sw:cy+sw, sx0:mid]=0.3; f[cy-sw:cy+sw, mid:sx1]=0.6
    f[cy-cw:cy+cw, cx-cw:cx+cw]=core_ratio(inc)
    if ang:
        M=cv2.getRotationMatrix2D((cx,cy),-ang,1.0); f=cv2.warpAffine(f,M,f.shape[::-1],borderValue=1.0)
    k=max(1,int(round(res/ss))); H2,W2=f.shape[0]//k*k,f.shape[1]//k*k
    g=f[:H2,:W2].reshape(H2//k,k,W2//k,k).mean(axis=(1,3))
    g=cv2.GaussianBlur(g,(0,0),0.5)          # NAC PSF ~ half a pixel
    return g,(cy//k, cx//k)
def paste_mul(I,f,y,x,anchor):
    ay,ax=anchor; y0,x0=y-ay,x-ax
    if y0<0 or x0<0 or y0+f.shape[0]>I.shape[0] or x0+f.shape[1]>I.shape[1]: return False
    I[y0:y0+f.shape[0],x0:x0+f.shape[1]]*=f; return True

# ---- empirical S6 patches (ratio to local background), raw orientation, shadow toward +x ----
S6SRC={'81':dict(fid='M117501284LC',y=2257,x=347,res=0.477,inc=81.64,rows=(-2,3),core=(-5,2),shadow=(2,42)),
       '63':dict(fid='M1354147470RC',y=1836,x=1085,res=0.889,inc=63.13,rows=(-2,2),core=(-2,1),shadow=(1,8))}
def s6_patch(key):
    s=S6SRC[key]; I,_=load_raw(s['fid'],'s6'); y,x=s['y'],s['x']
    W=I[y-10:y+11, x-20:x+70].astype(np.float64)
    bgrows=np.r_[0:6,15:21]; bg=np.nanmedian(W[bgrows],axis=0)
    k=9; bgs=np.array([np.nanmedian(bg[max(0,i-k//2):i+k//2+1]) for i in range(len(bg))])
    R=W/bgs[None,:]
    P=np.ones_like(R); r0,r1=s['rows']; c0,c1=s['core'][0],s['shadow'][1]
    P[10+r0:10+r1, 20+c0:20+c1]=R[10+r0:10+r1, 20+c0:20+c1]
    return np.clip(P,0.05,6).astype(np.float32),(10,20)
def adapt_patch(key,res_t,inc_t,ang_t=0.0,cap=4.5):
    """Scale S6 patch to target resolution; stretch only the shadow part by tan(inc_t)/tan(inc_s).
    key '81p': the 81 deg patch with the core's excess brightness also scaled by the tan ratio (physical model)."""
    blur=0.0
    if '_b' in key: key,b=key.split('_b'); blur=float(b)
    phys=key.endswith('p'); key=key.rstrip('p')
    s=S6SRC[key]; P,(ay,ax)=s6_patch(key); g=s['res']/res_t
    kx=np.tan(np.radians(min(inc_t,87)))/np.tan(np.radians(s['inc']))
    cut=ax+s['shadow'][0]
    if phys:
        C=P[:, :cut]; C=np.where(C>1, np.minimum(1+(C-1)*kx, cap), C); P=np.hstack([C,P[:,cut:]])
    A=np.log(P[:, :cut]); B=np.log(P[:, cut:])
    # upsample 8x, stretch, then area-average to target
    up=8
    A=cv2.resize(A,None,fx=up,fy=up,interpolation=cv2.INTER_LINEAR); B=cv2.resize(B,None,fx=up*kx,fy=up,interpolation=cv2.INTER_LINEAR)
    F=np.hstack([A,B])
    if ang_t:
        M=cv2.getRotationMatrix2D((ax*up,ay*up),-ang_t,1.0); F=cv2.warpAffine(F,M,F.shape[::-1],borderValue=0.0)
    F=cv2.resize(F,None,fx=g/up,fy=g/up,interpolation=cv2.INTER_AREA)
    if blur>0:
        F=np.pad(F,4); F=cv2.GaussianBlur(F,(0,0),blur); ay,ax=ay+4/g,ax+4/g
    return np.exp(F).astype(np.float32),(int(round(ay*g)),int(round(ax*g)))

# ---- along-track pixel scale: early NAC images have non-square pixels (e.g. 0.473 x 0.552 m) ----
def line_scale(d,m):
    """metres per image line from the footprint latitude span (index corners) and the label line count."""
    c=np.array(d['corners']); return (c[:,0].max()-c[:,0].min())*np.pi/180*1737.4e3/m['nl']
def load_sq(fid,tag,d):
    """oriented strip resampled to square pixels of size res (rows scaled by line_scale/res). returns A,m,ky"""
    A,m=load(fid,tag); ky=line_scale(d,m)/m['res']
    A=cv2.resize(np.nan_to_num(A,nan=np.nanmedian(A)),(A.shape[1],int(round(A.shape[0]*ky))),interpolation=cv2.INTER_LINEAR)
    return A,m,ky
