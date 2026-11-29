"""Synthetic-injection sensitivity test for the high-res 1966-vs-2026 detectors.
Injects rendered craters (NAC lighting: inc 58.7 deg, sun from east = +x) and albedo smudges into NAC b2 tiles,
reruns the detector score maps, and records recovery at each injected site."""
import sys, json, glob, numpy as np, cv2
from synth import *
cf={D:crater_factor(D) for D in CR}; sf={k:smudge_factor(*k) for k in SM}
res={f'crater_{D}':[] for D in CR}; res.update({f'smudge_{D}_{a}':[] for D,a in SM})
grid=[(y,x) for y in range(90,700,150) for x in range(90,700,150)]
for f,k in sel:
    d=np.load(f); nac=d['nac'].astype(np.float32); pre=d[k]; vraw=d[k+'_v']>0
    pos=[(y+int(rng.integers(-30,31)),x+int(rng.integers(-30,31))) for y,x in grid]
    H,W=vraw.shape; pos=[p for p in pos if 40<=p[0]<H-40 and 40<=p[1]<W-40 and vraw[p]]
    if not pos: continue
    b_c=crater_score(nac,pre,vraw); b_a=albedo_score(nac,pre,vraw)
    def peak(m,y,x,r=5): return float(m[max(0,y-r):y+r+1,max(0,x-r):x+r+1].max()) if m is not None else 0.0
    for D in CR:
        img=nac
        for y,x in pos: img=paste(img,cf[D],y,x)
        s=crater_score(img,pre,vraw)
        for y,x in pos: res[f'crater_{D}'].append((peak(s,y,x),peak(b_c,y,x)))
    for D,a in SM:
        img=nac
        for y,x in pos: img=paste(img,sf[(D,a)],y,x)
        s=albedo_score(img,pre,vraw)
        sg=1 if a>0 else -1
        for y,x in pos:
            r=int(max(4,D/PX/2))
            res[f'smudge_{D}_{a}'].append((peak(None if s is None else sg*s,y,x,r),peak(None if b_a is None else sg*b_a,y,x,r)))
    print(f,len(pos),flush=True)
json.dump(res,open('out/inject_results.json','w'))
print('\nrecovery (fraction of injected sites inside pre-image valid mask; baseline hits excluded)')
for key,v in res.items():
    v=np.array(v); keep=v[:,1]<(1.2 if key.startswith('crater') else 4.5); v=v[keep]
    if key.startswith('crater'): print(f'{key:16s} n={len(v):4d}  >1.2: {np.mean(v[:,0]>1.2):.2f}')
    else: print(f'{key:16s} n={len(v):4d}  >4.5: {np.mean(v[:,0]>4.5):.2f}  >9 (reviewed): {np.mean(v[:,0]>9):.2f}')
