"""Run detectors2 over every high-res tile, flag candidates inside the 3-sigma ballistic ellipse.
usage: detect_v2.py <crater_thr> <albedo_thr>"""
import sys, json, glob, numpy as np, cv2
from matplotlib.path import Path
sys.path.insert(0,'scripts')
from synth import crater_factor
from detectors2 import crater_z, albedo_z, templ
cthr,athr=float(sys.argv[1]),float(sys.argv[2])
T=[templ(crater_factor(D),0.8) for D in (4,7,12)]
geo=json.load(open('data/master_geo.json')); ell=Path(np.array(geo['ellipse'])); GT=json.load(open('data/lo_to_nac_b8.json'))
def inell(half,y,x):
    A=np.vstack([np.array(GT[f'5114_H3|{half}']['T']),[0,0,1]]); b=np.linalg.inv(A)@np.array([x/4,y/4,1.0])
    return bool(ell.contains_point(b[:2]))
def peaks(z,r): d=cv2.dilate(z,np.ones((2*r+1,2*r+1),np.uint8)); return (z==d)
C=[]; ell_area={}
for half in ['Lf','Rf']:
    for f in sorted(glob.glob(f'out/tiles_{half}/t_*.npz')):
        d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
        for k in [k for k in d.files if k.startswith('21') and not k.endswith('_v')]:
            nac=d['nac'].astype(np.float32); pre=d[k]; vraw=d[k+'_v']>0
            if vraw.sum()<20000: continue
            z,zb=crater_z(nac,pre,vraw,T); a=albedo_z(nac,pre,vraw)
            if z is None or a is None: continue
            # ellipse coverage bookkeeping on a coarse grid
            for yy in range(0,z.shape[0],32):
                for xx in range(0,z.shape[1],32):
                    if z[yy,xx]!=0 and inell(half,y0+yy,x0+xx): ell_area[(half,y0+yy,x0+xx)]=1
            p=peaks(z,7)&(z>cthr)&(zb<2.5)
            for y,x in zip(*np.where(p)): C.append(dict(kind='crater',tile=f,pre=k,half=half,y=int(y0+y),x=int(x0+x),score=float(z[y,x]),zb=float(zb[y,x])))
            aa=np.abs(a); p=peaks(aa,12)&(aa>athr)
            for y,x in zip(*np.where(p)): C.append(dict(kind='albedo',tile=f,pre=k,half=half,y=int(y0+y),x=int(x0+x),score=float(aa[y,x]),sign=int(np.sign(a[y,x]))))
# dedupe across overlapping pre layers
C.sort(key=lambda c:-c['score']); D=[]
for c in C:
    if all(not(c['half']==e['half'] and c['kind']==e['kind'] and (c['y']-e['y'])**2+(c['x']-e['x'])**2<15**2) for e in D): D.append(c)
for c in D: c['in_ell']=inell(c['half'],c['y'],c['x'])
json.dump(D,open('out/cands_v2.json','w'))
km2=len(ell_area)*(32*1.6)**2/1e6
print('ellipse area searched at high res ~%.1f km2 (ellipse total %.1f km2, semi-axes 6.0 x 4.5 km)'%(km2,np.pi*6*4.5))
for kind in ['crater','albedo']:
    E=[c for c in D if c['kind']==kind and c['in_ell']]; print(kind,'cands total',sum(c['kind']==kind for c in D),'in ellipse',len(E))
