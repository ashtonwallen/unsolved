"""Montage of stage-2 survivors (z>=thr at FA and H>=p10 of injected), with an adapted S6 reference first.
usage: soft_review2.py FID [FA=5] [HQ=10]"""
import sys, os, json, numpy as np, cv2
TAG=os.environ.get('TAG','ell'); MS='' if TAG=='ell' else '_'+TAG
from softlib import *
fid=sys.argv[1]; fa=sys.argv[2] if len(sys.argv)>2 else '5'; hq=sys.argv[3] if len(sys.argv)>3 else '10'
o=json.load(open(f'../out/soft/{fid}{MS}_measure.json')); t=o['table'][f'{hq}_{fa}']
d={x['id']:x for x in json.load(open('../data/nac_index.json'))}[fid]
res,inc,ang=d['res'],d['inc'],d['ssaz']-180; L=int(2.7*np.tan(np.radians(inc))/res)
I,m=load_raw(fid,TAG); V=np.nan_to_num(I,nan=np.nanmedian(I))
sv=[c for c in o['cands'] if c['z']>=t['thr'] and c['H']>=t['hcut']]
W=max(24,int(0.7*L)+10)
# reference: inject adapted S6 into a quiet spot of this strip
f,anc=adapt_patch(o['key'],res,inc,ang); ry,rx=V.shape[0]//2,V.shape[1]//2
REF=V[ry-W:ry+W,rx-W:rx+W].copy(); paste_mul(REF,f,W,W-L//2,anc)
def tile(c,lab):
    tt=cv2.resize(to8(c,0.5,99.5),(200,200),interpolation=cv2.INTER_NEAREST); tt=cv2.cvtColor(tt,cv2.COLOR_GRAY2BGR)
    cv2.putText(tt,lab,(2,12),0,0.38,(0,255,255),1); return tt
tiles=[tile(REF,'S6 model (inserted)')]
for i,c in enumerate(sv):
    y,x=c['y'],c['x']+L//2; ch=np.full((2*W,2*W),np.nan,np.float32)
    y0,x0=y-W,x-W; ys,xs=max(0,y0),max(0,x0); ye,xe=min(V.shape[0],y+W),min(V.shape[1],x+W)
    ch[ys-y0:ye-y0,xs-x0:xe-x0]=V[ys:ye,xs:xe]
    tiles.append(tile(ch,f"{i} z{c['z']:.1f} H{c['H']:.1f}"))
pages=[tiles[k:k+24] for k in range(0,len(tiles),24)]
for pi,pg in enumerate(pages):
    while len(pg)<24: pg.append(np.zeros((200,200,3),np.uint8))
    cv2.imwrite(f'../out/soft/rev2{MS}_{fid}_p{pi}.png',np.vstack([np.hstack(pg[r*6:(r+1)*6]) for r in range(4)]))
print(fid,'FA',fa,'Hcut',round(t['hcut'],2),'thr',round(t['thr'],2),'recovery',round(t['recovery'],2),'survivors',len(sv),'pages',len(pages))
