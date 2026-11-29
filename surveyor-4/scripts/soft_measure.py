"""Stage 2: measure shadow length (-> object height H) and width for detector peaks, and for injected S6 patches
in the same strip (calibration). usage: soft_measure.py FID KEY [ninj]"""
import sys, os, json, numpy as np, cv2
TAG=os.environ.get('TAG','ell'); MS='' if TAG=='ell' else '_'+TAG
from softlib import *
fid,key=sys.argv[1],sys.argv[2]; ninj=int(sys.argv[3]) if len(sys.argv)>3 else 300
d={x['id']:x for x in json.load(open('../data/nac_index.json'))}[fid]
res,inc,ang=d['res'],d['inc'],d['ssaz']-180; T=np.tan(np.radians(inc))
o=json.load(open(f'../out/soft/{fid}_{TAG}.json'))
I,m=load_raw(fid,TAG); V=np.nan_to_num(I,nan=np.nanmedian(I))
SNR=float(sys.argv[4]) if len(sys.argv)>4 else 0
mu=cv2.blur(V,(41,41)); dd=(V[:,1:]-V[:,:-1]); dark=mu[:,1:]<np.percentile(mu,5)
sig_n=float(1.4826*np.median(np.abs(dd[dark]-np.median(dd[dark])))/np.sqrt(2))
USE=(mu>=SNR*sig_n)&np.isfinite(I) if SNR>0 else np.isfinite(I)
print(f'noise sigma {sig_n:.5f} I/F, median ground {np.nanmedian(I):.5f}, usable fraction {USE.mean():.2f}')
Lexp=2.7*T/res; hw=max(1,int(round(0.7/res)))     # half-width of line band
TPL=None
def s6ncc(A,y,x):
    global TPL
    if TPL is None:
        f0,(ay,ax)=adapt_patch(key,res,inc,ang); t=np.log(f0); TPL=(t.astype(np.float32),ay,ax)
    t,ay,ax=TPL; h,w=t.shape; y0,x0=y-ay-3,x-ax-3
    if y0<0 or x0<0 or y0+h+6>A.shape[0] or x0+w+6>A.shape[1]: return -1.0
    P=A[y0:y0+h+6,x0:x0+w+6].astype(np.float32); P=np.log(np.maximum(P/np.median(P),0.03))
    return float(cv2.matchTemplate(P,t,cv2.TM_CCOEFF_NORMED).max())
def measure(A,y,x):
    """A: image; (y,x) detector peak (near core). Returns H (m), shadow width (m), shadow depth, core contrast."""
    n=int(2.2*Lexp)+12; W=int(4/res)+4
    y0,y1=y-W-2,y+W+3; x0,x1=x-8,x+n
    if y0<0 or x0<0 or y1>A.shape[0] or x1>A.shape[1]: return None
    P=A[y0:y1,x0:x1].astype(np.float64)
    if ang: 
        M=cv2.getRotationMatrix2D((8.0,float(W+2)),ang,1.0); P=cv2.warpAffine(P,M,P.shape[::-1],borderMode=cv2.BORDER_REFLECT)
    bg=np.median(P); R=np.log(np.maximum(P/bg,0.03)); cy=W+2
    # find shadow row: darkest band row near cy over the first half of expected length
    seg=R[cy-2:cy+3, 10:10+max(3,int(0.5*Lexp))].mean(1); cy=cy-2+int(np.argmin(seg))
    line=R[cy-hw:cy+hw+1].min(0)
    fw=int(np.ceil(1/res))+1
    fl=np.minimum(R[cy-hw-1-fw:cy-hw-1].mean(0), R[cy+hw+2:cy+hw+2+fw].mean(0))
    c=fl-line; c=np.convolve(c,np.ones(3)/3,'same')
    core=8; s0=core+1
    ref=np.median(c[s0:s0+max(3,int(0.3*Lexp))])
    if ref<0.15: return None
    above=c>0.25*ref; g=max(3,int(0.25*Lexp)); t=s0+2
    while t<len(c)-g and above[t:t+g].any(): t+=1
    L=t-s0+1.0
    # width: FWHM of darkness across rows, averaged over first half of shadow
    xs=slice(s0,s0+max(2,int(0.5*L)))
    prof=-(R[:,xs].mean(1)); prof-=np.median(prof); pk=prof[cy]
    wpx=(prof>0.5*pk).sum() if pk>0 else 99
    corec=R[cy-2:cy+3,core-4:core+2].max()
    return dict(H=L*res/T,w=wpx*res,depth=float(np.exp(-ref)),core=float(np.exp(corec)),ncc=s6ncc(A,y,x))
cands=[]
for p in o['peaks']:
    z,y,x=p[0],p[1],p[2]
    if not USE[y,x]: continue
    r=measure(V,y,x)
    if r: cands.append(dict(z=z,y=y,x=x,lat=p[3],lon=p[4],**r))
# calibration: inject S6 patch, record detector z (computed on a big window) and shape
f,anc=adapt_patch(key,res,inc,ang); rng=np.random.default_rng(3); cal=[]; valid=np.isfinite(I)
HW=max(300,int(5*Lexp)); tries=0
while len(cal)<ninj and tries<30*ninj:
    tries+=1; y=int(rng.integers(HW,V.shape[0]-HW)); x=int(rng.integers(HW,V.shape[1]-HW-int(2.5*Lexp)))
    if not valid[y-HW:y+HW,x-HW:x+HW].all() or not USE[y,x]: continue
    K=V[y-HW:y+HW, x-HW:x+HW].copy()
    if not paste_mul(K,f,HW,HW,anc): continue
    Z,_,_,_=lander_score(K,res,inc,H=2.7,ang=ang); z=float(Z[HW-3:HW+4,HW-3:HW+4].max())
    r=measure(K,HW,HW); cal.append(dict(z=z,**(r if r else dict(H=0,w=99,depth=1,core=1,ncc=s6ncc(K,HW,HW)))))
H=np.array([c['H'] for c in cal]); Wd=np.array([c['w'] for c in cal]); Zc=np.array([c['z'] for c in cal])
wmax=float(np.percentile(Wd[Wd<99],90)); res_tab={}
ufrac=float(np.mean([USE[p[1],p[2]] for p in o['peaks']])) if SNR>0 else 1.0
sc=np.array([p[0] for p in o['peaks'] if USE[p[1],p[2]]]); area=o['area_km2']*(USE[np.isfinite(I)].mean() if SNR>0 else 1.0)
print('usable area km2',round(area,1))
print(f'{fid} key {key}: injected H quartiles {np.percentile(H,[25,50,75]).round(2)}, width<= {wmax:.2f} m, n {len(cal)}')
Nc=np.array([c['ncc'] for c in cal]); print('injected S6 ncc quartiles',np.percentile(Nc,[10,25,50,75]).round(2))
print('candidate ncc (z>=FA2 thr) :',sorted([round(c['ncc'],2) for c in cands if c['z']>=float(sc[min(len(sc)-1,int(2*area))])],reverse=True))
for hq in (0,10,20):
    hcut=float(np.percentile(H,hq)) if hq else 0.0
    for fa in (2,5,10):
        n=int(fa*area); thr=float(sc[n]) if n<len(sc) else float(sc[-1])
        rec=float(np.mean((Zc>=thr)&(H>=hcut)))
        ps=[c for c in cands if c['z']>=thr and c['H']>=hcut]
        res_tab[f'{hq}_{fa}']=dict(hcut=hcut,thr=thr,recovery=rec,n=len(ps))
        print(f'  H>= {hcut:.2f} (p{hq}) FA {fa}/km2 thr {thr:.2f}: recovery {rec:.2f}, candidates {len(ps)}')
lo=hi=None; frac_cal=None
json.dump(dict(fid=fid,key=key,snr=SNR,usable_area=area,wmax=wmax,table=res_tab,Hcal=H.tolist(),Ncal=Nc.tolist(),Zcal=Zc.tolist(),cands=cands),open(f'../out/soft/{fid}{MS}_measure.json','w'))
