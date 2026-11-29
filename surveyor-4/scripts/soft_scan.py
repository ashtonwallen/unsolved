"""Intact-lander scan with injection calibration.
usage: soft_scan.py FID TAG [ninj_rounds]
TAG 'ell' scans the soft-landing union ellipse (padded 0.5 km); TAG 's6' runs on the S6 chip (whole chip)."""
import sys, json, numpy as np, cv2
from matplotlib.path import Path
from softlib import *
fid,tag=sys.argv[1],sys.argv[2]; rounds=int(sys.argv[3]) if len(sys.argv)>3 else 2
KEYS=sys.argv[4].split(',') if len(sys.argv)>4 else ['model']
d={x['id']:x for x in json.load(open('../data/nac_index.json'))}[fid]
res,inc,ang=d['res'],d['inc'],d['ssaz']-180
KM=1737.4*np.pi/180
def ellipse(lat0,lon0,a=6.5,b=5.0,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return Path(np.c_[lat0+y/KM, lon0+x/KM])
E1,E2=ellipse(0.414,358.352),ellipse(0.43,358.38)
I0,m=load_raw(fid,tag)
TH=3000; OV=300; rng=np.random.default_rng(7)
allpk=[]; inj={k:[] for k in KEYS}; area=0.0
for t0 in range(0,I0.shape[0],TH):
    a0=max(0,t0-OV); a1=min(I0.shape[0],t0+TH+OV)
    I=I0[a0:a1].copy()
    valid=np.isfinite(I)
    if valid.mean()<0.2: continue
    valid=cv2.erode(valid.astype(np.uint8),np.ones((41,41),np.uint8))>0
    # region mask
    if tag=='ell':
        gy,gx=np.mgrid[0:I.shape[0]:20,0:I.shape[1]:20]
        la,lo=rawgeo(d,m,gy+a0,gx); pts=np.c_[la.ravel(),lo.ravel()]
        ins=(E1.contains_points(pts)|E2.contains_points(pts)).reshape(gy.shape).astype(np.uint8)
        ins=cv2.resize(ins,(I.shape[1],I.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    else: ins=np.ones_like(valid)
    core=np.zeros_like(valid); core[(t0-a0):(t0-a0)+TH]=True
    R=valid&ins&core
    if R.sum()<1000: continue
    area+=R.sum()*res*res/1e6
    Z,zs,zb,L=lander_score(I,res,inc,H=2.7,ang=ang)
    Zm=np.where(R,Z,-99); mx=cv2.dilate(Zm,np.ones((15,15),np.uint8)); pk=(Zm==mx)&(Zm>4)
    for y,x in zip(*np.nonzero(pk)):
        la,lo=rawgeo(d,m,y+a0,x); allpk.append((float(Z[y,x]),int(y+a0),int(x),float(la),float(lo),float(zs[y,x]),float(zb[y,x])))
    # injections
    for key in KEYS:
      f,anc=lander_model(res,inc,ang) if key=='model' else adapt_patch(key,res,inc,ang)
      sp=max(150,4*L,f.shape[1]+40)
      for r in range(rounds):
        J=I.copy(); pos=[]
        oy,ox=rng.integers(0,sp,2)
        for y in range(oy+40,I.shape[0]-40,sp):
            for x in range(ox+40,I.shape[1]-f.shape[1],sp):
                if R[y,x] and paste_mul(J,f,y,x,anc): pos.append((y,x))
        if not pos: continue
        ZJ,_,_,_=lander_score(J,res,inc,H=2.7,ang=ang)
        for y,x in pos: inj[key].append(float(ZJ[y-3:y+4,x-3:x+4].max()))
    print(f'tile {t0}: area {area:.2f} km2, peaks {len(allpk)}, inj {[len(v) for v in inj.values()]}',flush=True)
allpk.sort(reverse=True); sc=np.array([p[0] for p in allpk]); inj={k:np.array(v) for k,v in inj.items()}
out=dict(fid=fid,tag=tag,res=res,inc=inc,area_km2=area,L=int(L),thr={},peaks=allpk[:2500],inj_median={k:float(np.median(v)) for k,v in inj.items() if len(v)},n_inj={k:len(v) for k,v in inj.items()})
for fa in (0.25,0.5,1,2,5):
    n=int(fa*area); thr=float(sc[n]) if n<len(sc) else 4.0
    out['thr'][str(fa)]=dict(thr=thr,recovery={k:float((v>=thr).mean()) for k,v in inj.items() if len(v)})
    print(f'false peaks {fa}/km2: thr {thr:.2f} recovery',{k:round(v,2) for k,v in out['thr'][str(fa)]['recovery'].items()})
print('injected median',out['inj_median'],'n',out['n_inj'])
import os; os.makedirs('../out/soft',exist_ok=True)
json.dump(out,open(f'../out/soft/{fid}_{tag}.json','w'))
