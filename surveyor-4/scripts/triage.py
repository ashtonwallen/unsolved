import sys, json, numpy as np, cv2
from PIL import Image, ImageDraw
half=sys.argv[1]; mode=sys.argv[2]; out=sys.argv[3]; K=int(sys.argv[4]) if len(sys.argv)>4 else 24
import os
C=json.load(open(os.environ.get('CANDS',f'out/cands_{half}.json')))
G=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def ln(a,s=20):
    m=G(a,s); v=G(a*a,s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
cache={}
def tile(f):
    if f not in cache: cache[f]=dict(np.load(f))
    return cache[f]
for c in C:
    d=tile(c['tile']); y0,x0=map(int,c['tile'].split('t_')[1][:-4].split('_'))
    y,x=c['y']-y0,c['x']-x0
    pk=[c['pre']] if 'pre' in c else [k for k in d if k.startswith('21') and not k.endswith('_v') and d[k+'_v'][y,x]>0]
    if not pk: c['ratio']=0; continue
    c.setdefault('zpre',c.get('score',0)); c.setdefault('apre',c.get('score',0))
    nN=ln(d['nac']); nP=ln(d[pk[0]])
    sl=(slice(max(0,y-4),y+5),slice(max(0,x-4),x+5))
    c['sN']=float(nN[sl].std()); c['sP']=float(nP[sl].std()); c['ratio']=c['sN']/max(c['sP'],0.05); c['pre']=pk[0]
if mode=='new':   # NAC has structure, pre doesn't
    S=sorted([c for c in C if c.get('ratio',0)>0],key=lambda c:-(c['apre']*min(c['ratio'],4)))
elif mode=='near':  # near a point given in argv
    py,px=int(sys.argv[5]),int(sys.argv[6]); S=sorted(C,key=lambda c:(c['y']-py)**2+(c['x']-px)**2)
else: S=C
S=S[:K]
json.dump(S,open(out.replace('.png','.json'),'w'))
R=40; Z=3  # half-size in b2 px, zoom
cells=[]
for i,c in enumerate(S):
    d=tile(c['tile']); y0,x0=map(int,c['tile'].split('t_')[1][:-4].split('_')); y,x=c['y']-y0,c['x']-x0
    ims=[]
    for k in [c.get('pre'), '5114_H3', 'nac']:
        if k is None or k not in d: ims.append(np.zeros((2*R,2*R),np.uint8)); continue
        a=np.pad(d[k],R,mode='edge')[y:y+2*R,x:x+2*R]
        lo,hi=np.percentile(a,[1,99]); ims.append((np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8))
    row=np.concatenate([np.pad(im,((0,0),(0,2)),constant_values=255) for im in ims],1)
    im=Image.fromarray(cv2.resize(row,None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST)).convert('RGB')
    dr=ImageDraw.Draw(im); dr.text((3,3),f"{i} y{c['y']} x{c['x']} z{c['zpre']:.1f} r{c.get('ratio',0):.1f}",fill=(255,255,0))
    cells.append(im)
cols=3; w,h=cells[0].size; rows=(len(cells)+cols-1)//cols
M=Image.new('RGB',(cols*(w+6),rows*(h+6)),(40,40,40))
for i,im in enumerate(cells): M.paste(im,((i%cols)*(w+6),(i//cols)*(h+6)))
M.save(out); print(M.size)
for i,c in enumerate(S): print(i,c['y'],c['x'],round(c['zpre'],1),round(c.get('ratio',0),2),c.get('z5'))
