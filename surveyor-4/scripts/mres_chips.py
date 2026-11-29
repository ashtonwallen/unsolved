import sys, json, numpy as np, cv2
from PIL import Image, ImageDraw
C=json.load(open('out/mres_cands.json')); idx=[int(i) for i in sys.argv[1].split(',')]; out=sys.argv[2]
post=np.load('out/mres_post.npy'); k=post.shape[1]/2048
pre={p:np.load(f'out/mres_{p}.npy') for p in ['1124_M','2121_M','3095_M']}
b4=np.load('data/lo/FRAME_5114_H3_b4.npy')
G=json.load(open('data/lo_to_nac_b8.json'))
NAC={h:np.load(f'data/nac/{h}_b2.npy',mmap_mode='r') for h in ['Lf','Rf']}
R=30
def norm(a):
    a=np.nan_to_num(np.asarray(a,np.float32),nan=np.nanmedian(a)); lo,hi=np.percentile(a,[1,99]); return (np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
def nac_chip(x,y):
    bx,by=x/k,y/k
    for h in ['Rf','Lf']:
        T=np.array(G[f'5114_H3|{h}']['T']); cx,cy=(T@[bx,by,1])*4
        N=NAC[h]
        if 100<cx<N.shape[1]-100 and 100<cy<N.shape[0]-100:
            s=4.9/1.56; r=int(R*s)
            a=np.asarray(N[int(cy)-r:int(cy)+r,int(cx)-r:int(cx)+r],np.float32)
            return cv2.resize(a,(2*R*4,2*R*4)),h,(int(cx),int(cy))
    return None,None,None
rows=[]
for i in idx:
    c=C[i]; x,y=c['x'],c['y']; ims=[]
    for p in ['1124_M','2121_M','3095_M']:
        ims.append(cv2.resize(norm(pre[p][y-R:y+R,x-R:x+R]),(2*R*4,2*R*4),interpolation=cv2.INTER_CUBIC))
    ims.append(cv2.resize(norm(b4[2*y-2*R:2*y+2*R,2*x-2*R:2*x+2*R]),(2*R*4,2*R*4),interpolation=cv2.INTER_CUBIC))
    nc,h,pos=nac_chip(x,y); ims.append(norm(nc) if nc is not None else np.zeros((2*R*4,2*R*4),np.uint8))
    row=np.concatenate([np.pad(im,((0,4),(0,4)),constant_values=255) for im in ims],1)
    im=Image.fromarray(row).convert('RGB'); d=ImageDraw.Draw(im)
    d.text((4,4),f"#{i} post({x},{y}) z{c['z']:.1f} {c['z3']} NAC {h}{pos}",fill=(255,255,0))
    for j in range(5): d.ellipse([j*244+120-14,120-14,j*244+120+14,120+14],outline=(255,0,0))
    rows.append(im); print(i,x,y,c['z3'],h,pos)
W=max(r.width for r in rows); M=Image.new('RGB',(W,sum(r.height for r in rows)),(0,0,0)); yy=0
for r in rows: M.paste(r,(0,yy)); yy+=r.height
M.save(out)
