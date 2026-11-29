"""New-crater detector: crater dipole present in NAC (blurred to LO res) but absent in pre-crash LO2, in well-registered areas."""
import sys, json, glob, numpy as np, cv2
half=sys.argv[1]
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def ln(a,s=15):
    m=G(a,s); v=G(a*a,s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
def dip(a,s):  # crater dipole (bright west, dark east) -> positive
    return -cv2.Sobel(G(a,s),cv2.CV_32F,1,0,ksize=3)
def lncc(a,b,m,s=12):
    w=G(m,s)+1e-6; ma=G(a*m,s)/w; mb=G(b*m,s)/w
    va=G(a*a*m,s)/w-ma*ma; vb=G(b*b*m,s)/w-mb*mb; c=G(a*b*m,s)/w-ma*mb
    return c/np.sqrt(np.maximum(va*vb,1e-6))
C=[]
for f in sorted(glob.glob(f'out/tiles_{half}/t_*.npz')):
    d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
    pres=[k for k in d.files if k.startswith('21') and not k.endswith('_v')]
    if not pres: continue
    nac=d['nac']; nb=G(nac,1.3)
    for k in pres:
        pre=d[k]; v=(d[k+'_v']>0)
        lo,hi=np.percentile(pre[v],[0.5,99.5]) if v.any() else (0,0)
        v&=(pre>lo)&(pre<hi)
        v=cv2.erode(v.astype(np.uint8),np.ones((21,21),np.uint8))>0
        if v.mean()<0.05: continue
        A=ln(nb); B=ln(pre)
        r=lncc(A,B,v.astype(np.float32))
        for s in [1.5,3.0]:
            dn=dip(A,s); dp=dip(B,s)
            sc=np.percentile(np.abs(dn[v]),99); scp=np.percentile(np.abs(dp[v]),99)
            dn/=sc; dp/=scp
            score=(dn-np.maximum(dp,0))*(r>0.55)*v
            dil=cv2.dilate(score,np.ones((21,21),np.uint8))
            ys,xs=np.where((score==dil)&(score>1.2))
            for y,x in zip(ys,xs):
                C.append(dict(tile=f,pre=k,y=int(y0+y),x=int(x0+x),s=s,score=float(score[y,x]),dn=float(dn[y,x]),dp=float(dp[y,x]),ncc=float(r[y,x])))
C.sort(key=lambda c:-c['score'])
# dedupe
D=[]
for c in C:
    if all((c['y']-e['y'])**2+(c['x']-e['x'])**2>15**2 for e in D): D.append(c)
json.dump(D,open(f'out/cands2_{half}.json','w'))
print(len(D))
for c in D[:30]: print(c['y'],c['x'],c['pre'],c['s'],round(c['score'],2),round(c['dn'],2),round(c['dp'],2),round(c['ncc'],2))
