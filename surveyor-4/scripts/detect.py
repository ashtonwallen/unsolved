import sys, json, glob, numpy as np, cv2
half=sys.argv[1]
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def resid(y,x,m,s=10):
    m=m.astype(np.float32); w=G(m,s)+1e-6
    mx=G(x*m,s)/w; my=G(y*m,s)/w; vx=G(x*x*m,s)/w-mx*mx; cxy=G(x*y*m,s)/w-mx*my
    a=cxy/np.maximum(vx,1e-3); r=y-(a*x+my-a*mx)
    sd=np.sqrt(G(r*r*m,30)/(G(m,30)+1e-6)); z=r/np.maximum(sd,1e-3); z[m==0]=0; return z
C=[]
for f in sorted(glob.glob(f'out/tiles_{half}/t_*.npz')):
    d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
    pres=[k for k in d.files if k.startswith('21') and not k.endswith('_v')]
    if not pres: continue
    nac=d['nac']
    # combine pre layers (take first valid per pixel)
    zp=np.zeros_like(nac); cov=np.zeros(nac.shape,np.uint8)
    for k in pres:
        v=d[k+'_v']>0; z=resid(nac,d[k],v); zp=np.where(v&(cov==0),z,zp); cov|=v
    z5=resid(nac,d['5114_H3'],d['5114_H3_v']>0) if '5114_H3' in d.files else None
    zs=G(zp,1.2)
    # blobs: local maxima of |zs|
    a=np.abs(zs)*(cov>0)
    a=a*(cv2.erode(cov,np.ones((25,25),np.uint8))>0)
    dil=cv2.dilate(a,np.ones((15,15),np.uint8))
    ys,xs=np.where((a==dil)&(a>3.0))
    for y,x in zip(ys,xs):
        e5=None
        if z5 is not None and d['5114_H3_v'][y,x]>0: e5=float(np.abs(G(z5,1.2))[max(0,y-3):y+4,max(0,x-3):x+4].max())
        C.append(dict(tile=f,y=int(y0+y),x=int(x0+x),zpre=float(zs[y,x]),apre=float(a[y,x]),z5=e5))
C.sort(key=lambda c:-c['apre'])
json.dump(C,open(f'out/cands_{half}.json','w'))
print(len(C)); 
for c in C[:40]: print(c['y'],c['x'],round(c['zpre'],1),None if c['z5'] is None else round(c['z5'],1))
