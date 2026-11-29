"""Sensitivity + false-alarm test for detectors2 on the same 36 tiles as inject.py."""
import sys, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from synth import crater_factor, smudge_factor, paste, sel, CR, SM, grid, PX
from detectors2 import crater_z, albedo_z, templ
rng=np.random.default_rng(2)
T=[templ(crater_factor(D),0.8) for D in (4,7,12)]
cf={D:crater_factor(D) for D in CR}; sf={k:smudge_factor(*k) for k in SM}
def peaks(z,r=7): d=cv2.dilate(z,np.ones((2*r+1,2*r+1),np.uint8)); return (z==d)&(z>0)
res={}; FA={'crater':[], 'albedo':[]}; area=0
pk=lambda m,y,x,r=5: float(m[max(0,y-r):y+r+1,max(0,x-r):x+r+1].max())
for f,k in sel:
    d=np.load(f); nac=d['nac'].astype(np.float32); pre=d[k]; vraw=d[k+'_v']>0; H,W=vraw.shape
    z0,zb0=crater_z(nac,pre,vraw,T); a0=albedo_z(nac,pre,vraw)
    if z0 is None or a0 is None: continue
    good=(z0!=0); area+=good.sum()*PX*PX/1e6
    p=peaks(z0); FA['crater']+=list(z0[p&(zb0<2.5)]); FA['albedo']+=list(np.abs(a0)[peaks(np.abs(a0),12)])
    pos=[(y+int(rng.integers(-30,31)),x+int(rng.integers(-30,31))) for y,x in grid]
    pos=[q for q in pos if 40<=q[0]<H-40 and 40<=q[1]<W-40 and vraw[q]]
    for D in CR:
        img=nac
        for y,x in pos: img=paste(img,cf[D],y,x)
        z,zb=crater_z(img,pre,vraw,T)
        res.setdefault(f'crater_{D}',[]).extend([(pk(z,y,x),pk(z0,y,x),pk(zb,y,x,2)) for y,x in pos])
    for D,a in SM:
        img=nac
        for y,x in pos: img=paste(img,sf[(D,a)],y,x)
        z=albedo_z(img,pre,vraw); sg=np.sign(a); r=int(max(4,D/PX/3))
        res.setdefault(f'smudge_{D}_{a}',[]).extend([(pk(sg*z,y,x,r),pk(sg*a0,y,x,r),0) for y,x in pos])
print('tile area km2 %.1f'%area)
thr={}
for kk,v in FA.items():
    v=np.sort(np.array(v))[::-1]
    for dens in [2,5,10]:
        n=int(dens*area); thr[(kk,dens)]=v[n] if n<len(v) else 0
        print(f'{kk}: threshold for {dens} false peaks/km2 = {thr[(kk,dens)]:.2f}')
json.dump({k:np.array(v).tolist() for k,v in res.items()},open('out/inject2_results.json','w'))
for key,v in res.items():
    v=np.array(v); kind='crater' if key.startswith('crater') else 'albedo'
    keep=v[:,1]<thr[(kind,10)]; v=v[keep]
    ok=lambda t:(v[:,0]>t)&((v[:,2]<2.5) if kind=='crater' else True)
    print(f'{key:16s} n={len(v):4d} '+'  '.join(f'@{dens}/km2: {np.mean(ok(thr[(kind,dens)])):.2f}' for dens in [2,5,10]))
