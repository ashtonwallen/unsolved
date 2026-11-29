import json, numpy as np, cv2
from PIL import Image, ImageDraw
from matplotlib.path import Path
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def ln(a,s=20):
    m=G(a,s); v=G(a*a,s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
def lncc(a,b,m,s=15):
    w=G(m,s)+1e-6; ma=G(a*m,s)/w; mb=G(b*m,s)/w
    va=G(a*a*m,s)/w-ma*ma; vb=G(b*b*m,s)/w-mb*mb; c=G(a*b*m,s)/w-ma*mb
    return c/np.sqrt(np.maximum(va*vb,1e-6))
def resid(y,x,m,s=8):
    m=m.astype(np.float32); w=G(m,s)+1e-6
    mx=G(x*m,s)/w; my=G(y*m,s)/w; vx=G(x*x*m,s)/w-mx*mx; cxy=G(x*y*m,s)/w-mx*my
    a=cxy/np.maximum(vx,1e-6); r=y-(a*x+my-a*mx)
    sd=np.sqrt(G(r*r*m,25)/(G(m,25)+1e-6)); z=r/np.maximum(sd,1e-6); z[m==0]=0; return z
post=np.load('out/mres_post.npy'); H,W=post.shape
geo=json.load(open('data/master_geo.json'))
k=post.shape[1]/2048  # browse->this scale
ell=np.array(geo['ellipse'])*k
inside=Path(ell).contains_points(np.c_[np.mgrid[0:H,0:W][1].ravel(),np.mgrid[0:H,0:W][0].ravel()]).reshape(H,W)
Z=[];N=[];V=[]
for pid in ['2121_M','1124_M','3095_M']:
    w=np.load(f'out/mres_{pid}.npy'); m=np.load(f'out/mres_{pid}_v.npy')
    # blur post to approx match M resolution
    pb=G(post,1.0)
    n=lncc(ln(pb),ln(w),m.astype(np.float32)); good=m&(n>0.5)
    z=resid(pb,w,good); Z.append(G(z,1.5)); N.append(n); V.append(good)
    print(pid,'good frac in ellipse',round((good&inside).sum()/inside.sum(),3),'median ncc',round(float(np.median(n[m&inside])),3))
Z=np.array(Z); V=np.array(V)
allv=V.all(0)&inside
# consistent change: same sign in all three, take min |z|
zmin=np.where(np.sign(Z).sum(0)==3,Z.min(0),np.where(np.sign(Z).sum(0)==-3,Z.max(0),0))*allv
nv=V.sum(0)
np.save('out/mres_zmin.npy',zmin)
print('ellipse px',inside.sum(),'covered by all 3',allv.sum())
a=np.abs(zmin); dil=cv2.dilate(a,np.ones((15,15),np.uint8))
ys,xs=np.where((a==dil)&(a>2.5))
C=sorted([dict(y=int(y),x=int(x),z=float(zmin[y,x]),z3=[round(float(Z[i,y,x]),1) for i in range(3)]) for y,x in zip(ys,xs)],key=lambda c:-abs(c['z']))
json.dump(C,open('out/mres_cands.json','w'))
print(len(C))
for c in C[:25]: print(c)
# map
def u8(a,lo,hi): return (np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)
P=Image.fromarray(u8(post,*np.percentile(post,[1,99.5]))).convert('RGB'); d=ImageDraw.Draw(P)
d.line([tuple(p) for p in ell]+[tuple(ell[0])],fill=(255,0,0),width=4)
cov=Image.fromarray((allv*80).astype(np.uint8))
for i,c in enumerate(C[:25]): d.ellipse([c['x']-12,c['y']-12,c['x']+12,c['y']+12],outline=(0,255,0) if c['z']>0 else (0,128,255),width=3); d.text((c['x']+14,c['y']-6),str(i),fill=(255,255,0))
for kk,col in [('S6',(255,0,255)),('BAL_mod',(255,255,0)),('BAL_1967',(255,128,0))]:
    x,y=np.array(geo['pts'][kk])*k; d.rectangle([x-10,y-10,x+10,y+10],outline=col,width=3)
P.resize((P.width//2,P.height//2)).save('out/mres_map.png')
