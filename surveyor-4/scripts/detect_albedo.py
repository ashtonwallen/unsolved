"""Albedo-change blobs (10-60 m) between pre LO2 and NAC in well-registered interior areas."""
import sys, json, glob, numpy as np, cv2
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def lncc(a,b,m,s=15):
    w=G(m,s)+1e-6; ma=G(a*m,s)/w; mb=G(b*m,s)/w
    va=G(a*a*m,s)/w-ma*ma; vb=G(b*b*m,s)/w-mb*mb; c=G(a*b*m,s)/w-ma*mb
    return c/np.sqrt(np.maximum(va*vb,1e-6))
C=[]
for half in ['Lf','Rf']:
  for f in sorted(glob.glob(f'out/tiles_{half}/t_*.npz')):
    d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
    for k in [k for k in d.files if k.startswith('21') and not k.endswith('_v')]:
        nac=d['nac']; pre=d[k]; v=d[k+'_v']>0
        if v.sum()<20000: continue
        lo,hi=np.percentile(pre[v],[0.5,99.5]); v&=(pre>lo)&(pre<hi)
        v=cv2.erode(v.astype(np.uint8),np.ones((41,41),np.uint8))>0
        if v.sum()<5000: continue
        m=v.astype(np.float32)
        # log-ratio after local linear fit at large scale (photometric diffs), then band-pass for 10-60 m blobs
        ln_n=np.log(np.maximum(nac,1)); ln_p=np.log(np.maximum(pre,1))
        s=30; w=G(m,s)+1e-6
        mx=G(ln_p*m,s)/w; my=G(ln_n*m,s)/w; vx=G(ln_p**2*m,s)/w-mx*mx; cxy=G(ln_p*ln_n*m,s)/w-mx*my
        a=cxy/np.maximum(vx,1e-6); r=(ln_n-(a*ln_p+my-a*mx))*m
        bp=G(r,3)-G(r,20)          # ~5-30 px blobs (8-45 m)
        sd=np.std(bp[v]); z=bp/sd*v
        ncc=lncc(G(nac,1.5),pre,m)
        for sign in [1,-1]:
            zz=sign*z*(ncc>0.6)
            dil=cv2.dilate(zz,np.ones((31,31),np.uint8))
            ys,xs=np.where((zz==dil)&(zz>4.5))
            for y,x in zip(ys,xs): C.append(dict(tile=f,pre=k,half=half,y=int(y0+y),x=int(x0+x),score=float(zz[y,x]),sign=sign,ncc=float(ncc[y,x])))
C.sort(key=lambda c:-c['score'])
for half in ['Lf','Rf']:
    json.dump([c for c in C if c['half']==half],open(f'out/cands3_{half}.json','w'))
print(len(C)); 
for c in C[:30]: print(c['half'],c['y'],c['x'],c['pre'],c['sign'],round(c['score'],1),round(c['ncc'],2))
