"""Shared synthetic-injection pieces (crater rendering, smudges, tile sample). Split out of inject.py."""
import sys, json, glob, numpy as np, cv2
sys.path.insert(0,'scripts')
from detectors import crater_score, albedo_score
rng=np.random.default_rng(1)
PX=1.6; INC=np.radians(58.7); SS=8   # m per b2 px, sun incidence, supersample
def crater_factor(Dm, dD=0.15, inc=None):
    INC_=INC if inc is None else np.radians(inc)
    R=Dm/2/PX*SS; n=int(R*6)|1; c=n//2
    y,x=np.mgrid[:n,:n]-c; r=np.hypot(x,y)/R
    d=dD*2*R; hr=0.04*2*R
    h=np.where(r<1, d*(r**2-1)+hr, hr*np.minimum(1,1/np.maximum(r,1e-6)**3))
    hy,hx=np.gradient(h); nz=1/np.sqrt(1+hx**2+hy**2)
    f=np.maximum((-hx*np.sin(INC_)+np.cos(INC_))*nz,0)/np.cos(INC_)
    # cast shadows from sun at +x: blocked if any point to the east rises above the ray
    t=1/np.tan(INC_); sh=np.zeros_like(h,bool); run=np.full(n,-1e9)
    for j in range(n-1,-1,-1):
        run=np.maximum(run-t,h[:,j]) if j<n-1 else h[:,j]
        sh[:,j]=run>h[:,j]+1e-6; run=np.maximum(run,h[:,j])
    f[sh]=0.03
    m=n//SS*SS; f=f[:m,:m].reshape(m//SS,SS,m//SS,SS).mean((1,3))
    return cv2.GaussianBlur(f.astype(np.float32),(0,0),0.5)
def smudge_factor(Dm,amp):
    R=Dm/2/PX; n=int(R*4+12)|1; c=n//2; y,x=np.mgrid[:n,:n]-c; r=np.hypot(x,y)
    p=1/(1+np.exp((r-R)/max(R*0.2,0.6)))
    return (1+amp*p).astype(np.float32)
def paste(img,f,y,x):
    h,w=f.shape; y0,x0=y-h//2,x-w//2; out=img.copy(); out[y0:y0+h,x0:x0+w]*=f; return out
tiles=[]
for half in ['Lf','Rf']:
    for t in json.load(open(f'out/tiles_{half}/summary.json')):
        ks=[k for k,v in t['layers'].items() if k.startswith('21') and v[1]>=0.7]
        if ks: tiles.append((f"out/tiles_{half}/t_{t['y0']}_{t['x0']}.npz",ks[0]))
sel=[tiles[i] for i in rng.choice(len(tiles),min(36,len(tiles)),replace=False)]
CR=[3,4,6,8,12]; SM=[(D,a) for D in [10,20,40] for a in [-0.2,-0.1,-0.05,0.05,0.1,0.2]]
grid=[(y,x) for y in range(90,700,150) for x in range(90,700,150)]
