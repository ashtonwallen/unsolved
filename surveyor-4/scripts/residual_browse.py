import sys, json, numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0,'scripts')
def ld(f):
    a=np.array(Image.open(f)).astype(np.float32); a[a<=0]=np.nan; return a
post=ld('data/browse/5114_H3.png'); post=np.nan_to_num(post,nan=np.nanmedian(post))
pres=np.load('out/change_stack_pre.npy'); vals=np.load('out/change_stack_valid.npy'); files=json.load(open('out/change_stack_files.json'))
geo=json.load(open('data/master_geo.json'))
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def resid(post,pre,valid,s=12):
    m=valid.astype(np.float32)
    w=G(m,s)+1e-6
    mx=G(pre*m,s)/w; my=G(post*m,s)/w
    vx=G(pre*pre*m,s)/w-mx*mx; cxy=G(pre*post*m,s)/w-mx*my
    a=cxy/np.maximum(vx,1e-3); b=my-a*mx
    r=post-(a*pre+b)
    sd=np.sqrt(G(r*r*m,40)/(G(m,40)+1e-6))
    z=r/np.maximum(sd,1e-3); z[valid==0]=0
    return z
Z=[]; 
for f,p,v in zip(files,pres,vals):
    z=resid(post,p,v); Z.append(z)
Z=np.array(Z); cover=(vals>0).sum(0)
# combine: mean z over covering pre frames
zc=np.where(cover>0,Z.sum(0)/np.maximum(cover,1),0)
np.save('out/zc_browse.npy',zc)
# overview image: post | zc with ellipse
def u8(a,lo,hi): return (np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)
P=Image.fromarray(u8(post,*np.percentile(post,[1,99.5]))).convert('RGB')
Zi=Image.fromarray(u8(zc,-6,6)).convert('RGB')
for im in (P,Zi):
    d=ImageDraw.Draw(im); E=[tuple(p) for p in geo['ellipse']]; d.line(E+[E[0]],fill=(255,0,0),width=3)
    for k,c in [('S6',(0,255,0)),('BAL_mod',(255,255,0)),('BAL_1967',(255,128,0))]:
        x,y=geo['pts'][k]; d.ellipse([x-8,y-8,x+8,y+8],outline=c,width=3)
W=Image.new('RGB',(P.width*2+10,P.height),(255,255,255)); W.paste(P,(0,0)); W.paste(Zi,(P.width+10,0))
W.resize((W.width//2,W.height//2)).save('out/change_overview.png')
# top candidates inside ellipse (both signs), blob-level
from matplotlib.path import Path
pth=Path(np.array(geo['ellipse'])); yy,xx=np.mgrid[0:zc.shape[0],0:zc.shape[1]]
inside=pth.contains_points(np.c_[xx.ravel(),yy.ravel()]).reshape(zc.shape)&(cover>0)
za=np.abs(G(zc,1.5))*inside
cands=[]
tmp=za.copy()
for i in range(25):
    y,x=np.unravel_index(np.argmax(tmp),tmp.shape)
    if tmp[y,x]<=0: break
    cands.append((int(x),int(y),float(G(zc,1.5)[y,x]),int(cover[y,x])))
    tmp[max(0,y-15):y+16,max(0,x-15):x+16]=0
json.dump(cands,open('out/cands_browse.json','w'))
print('inside-ellipse covered px',int(inside.sum()),'of ellipse px',int(pth.contains_points(np.c_[xx.ravel(),yy.ravel()]).sum()))
for c in cands[:25]: print(c)
