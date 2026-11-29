"""Two-epoch pre-crash test where LO2 2121_H3 and 2113_H1 overlap (Lf): a candidate must be new relative to BOTH 1966 images.
Calibrates false-alarm density, measures injection recovery, lists and montages candidates."""
import sys, json, glob, numpy as np, cv2
from matplotlib.path import Path
sys.path.insert(0,'scripts')
from synth import crater_factor, smudge_factor, paste, PX
from detectors2 import crater_z, albedo_z, templ
rng=np.random.default_rng(3)
T=[templ(crater_factor(D),0.8) for D in (4,7,12)]
mx=lambda a,r=2: cv2.dilate(a,np.ones((2*r+1,2*r+1),np.uint8))
geo=json.load(open('data/master_geo.json')); ell=Path(np.array(geo['ellipse'])); GT=json.load(open('data/lo_to_nac_b8.json'))
def inell(y,x):
    A=np.vstack([np.array(GT['5114_H3|Lf']['T']),[0,0,1]]); b=np.linalg.inv(A)@np.array([x/4,y/4,1.0]); return bool(ell.contains_point(b[:2]))
def maps(nac,p1,p2,v):
    z1,b1=crater_z(nac,p1,v,T); z2,b2=crater_z(nac,p2,v,T)
    a1=albedo_z(nac,p1,v); a2=albedo_z(nac,p2,v)
    if any(m is None for m in (z1,z2,a1,a2)): return None
    zc=np.minimum(mx(z1),mx(z2))*((mx(b1)<2.5)&(mx(b2)<2.5))
    ap=np.minimum(mx(np.maximum(a1,0)),mx(np.maximum(a2,0))); an=np.minimum(mx(np.maximum(-a1,0)),mx(np.maximum(-a2,0)))
    return zc, ap, an
def peaks(z,r): return (z==mx(z,r))&(z>0)
tiles=[]
for f in sorted(glob.glob('out/tiles_Lf/t_*.npz')):
    d=np.load(f)
    if '2113_H1' in d.files:
        p1=[k for k in ('2121_H3','2121_H2') if k in d.files]
        if p1: tiles.append((f,p1[0]))
print('tiles',len(tiles))
FA={'c':[],'a':[]}; area=0; C=[]; INJ={}
CR=[3,4,6]; SM=[(10,-0.1),(10,0.1),(20,-0.1),(20,0.1),(10,-0.2),(20,0.2)]
grid=[(y,x) for y in range(90,700,150) for x in range(90,700,150)]
pk=lambda m,y,x,r=5: float(m[max(0,y-r):y+r+1,max(0,x-r):x+r+1].max())
for f,k1 in tiles:
    d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
    nac=d['nac'].astype(np.float32); p1=d[k1]; p2=d['2113_H1']; v=(d[k1+'_v']>0)&(d['2113_H1_v']>0)
    if v.sum()<20000: continue
    M=maps(nac,p1,p2,v)
    if M is None: continue
    zc,ap,an=M; good=zc!=0; area+=v.sum()*PX*PX/1e6
    FA['c']+=list(zc[peaks(zc,7)]); aa=np.maximum(ap,an); FA['a']+=list(aa[peaks(aa,12)])
    for y,x in zip(*np.where(peaks(zc,7)&(zc>4))): C.append(dict(kind='crater',y=int(y0+y),x=int(x0+x),score=float(zc[y,x]),tile=f,pre=k1))
    for y,x in zip(*np.where(peaks(aa,12)&(aa>4))): C.append(dict(kind='albedo',y=int(y0+y),x=int(x0+x),score=float(aa[y,x]),sign=1 if ap[y,x]>=an[y,x] else -1,tile=f,pre=k1))
    H,W=v.shape; pos=[(y+int(rng.integers(-30,31)),x+int(rng.integers(-30,31))) for y,x in grid]
    pos=[q for q in pos if 40<=q[0]<H-40 and 40<=q[1]<W-40 and v[q]]
    for D in CR:
        img=nac
        for y,x in pos: img=paste(img,crater_factor(D),y,x)
        m=maps(img,p1,p2,v); INJ.setdefault(f'crater_{D}',[]).extend([(pk(m[0],y,x),pk(zc,y,x)) for y,x in pos])
    for D,a in SM:
        img=nac
        for y,x in pos: img=paste(img,smudge_factor(D,a),y,x)
        m=maps(img,p1,p2,v); s=m[1] if a>0 else m[2]; s0=ap if a>0 else an; r=int(max(4,D/PX/3))
        INJ.setdefault(f'smudge_{D}_{a}',[]).extend([(pk(s,y,x,r),pk(s0,y,x,r)) for y,x in pos])
print('two-epoch area km2 %.1f'%area)
thr={}
for kk,vv in FA.items():
    vv=np.sort(np.array(vv))[::-1]
    for dens in [1,2,5]:
        n=int(dens*area); thr[(kk,dens)]=vv[n] if n<len(vv) else 0; print(f'{kk}: thr @{dens}/km2 = {thr[(kk,dens)]:.2f}')
for key,vv in INJ.items():
    vv=np.array(vv); kk='c' if key.startswith('crater') else 'a'; vv=vv[vv[:,1]<thr[(kk,5)]]
    print(f'{key:16s} n={len(vv):3d} '+'  '.join(f'@{dens}/km2 {np.mean(vv[:,0]>thr[(kk,dens)]):.2f}' for dens in [1,2,5]))
for c in C: c['in_ell']=inell(c['y'],c['x'])
sel=[c for c in C if c['in_ell'] and c['score']>thr[('c' if c['kind']=='crater' else 'a',2)]]
sel.sort(key=lambda c:-c['score']); json.dump(sel,open('out/cands_dual.json','w'))
print('in-ellipse candidates above 2/km2 thr:',sum(c['kind']=='crater' for c in sel),'crater,',sum(c['kind']=='albedo' for c in sel),'albedo')
R=28; Z=3; rows=[]
for i,c in enumerate(sel[:18]):
    d=np.load(c['tile']); y0,x0=map(int,c['tile'].split('t_')[1][:-4].split('_')); y,x=c['y']-y0,c['x']-x0; ims=[]
    for k in [c['pre'],'2113_H1','nac']:
        a=np.pad(d[k],R,mode='edge')[y:y+2*R,x:x+2*R]; lo,hi=np.percentile(a,[1,99]); ims.append((np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)[::-1])
    row=cv2.resize(np.concatenate([np.pad(im,((0,0),(0,2)),constant_values=255) for im in ims],1),None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC)
    cv2.putText(row,f"{i} {c['kind'][0]} {c['score']:.1f}",(4,14),0,0.45,255,1); rows.append(np.pad(row,((0,4),(0,8)),constant_values=40))
if rows:
    cols=3; h,w=rows[0].shape; n=len(rows); g=np.full((((n+cols-1)//cols)*h,cols*w),40,np.uint8)
    for i,r in enumerate(rows): g[(i//cols)*h:(i//cols+1)*h,(i%cols)*w:(i%cols+1)*w]=r
    cv2.imwrite('out/triage_dual.png',g)
