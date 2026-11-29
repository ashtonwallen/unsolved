"""Add extra pre-crash layers to existing tiles (rows given) without recomputing the others. usage: half pre_ids rows"""
import sys, json, numpy as np, cv2, os
sys.path.insert(0,'scripts')
from feat import to8, match
half=sys.argv[1]; ROWS=[int(v) for v in sys.argv[3].split(",")]
pre_ids=sys.argv[2].split(',')   # e.g. 2121_H2,2121_H3,2113_H1,2113_H2
TS=768; PAD=128
N=np.load(f'data/nac/{half}_b2.npy',mmap_mode='r')
G=json.load(open('data/lo_to_nac_b8.json'))
BR=10.11/4   # browse px -> b4 px factor (b4 = browse*2.5275)
def A3(T): return np.vstack([np.array(T),[0,0,1]])
def b4_to_b2(T8):  # browse->b8 affine  => b4->b2 affine
    return np.diag([4,4,1.0])@A3(T8)@np.diag([1/BR,1/BR,1.0])
LO={}
for pid in pre_ids:
    k=f'{pid}|{half}'
    if k in G and G[k]['n']>=30:
        LO[pid]=(np.load(f'data/lo/FRAME_{pid}_b4.npy',mmap_mode='r'), b4_to_b2(G[k]['T']))
print('using',list(LO))
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def lnorm(a,s=20):
    m=cv2.GaussianBlur(a,(0,0),s); v=cv2.GaussianBlur(a*a,(0,0),s)-m*m
    return (a-m)/np.sqrt(np.maximum(v,1e-6))
def warp_tile(img,A,x0,y0,w,h):
    # A maps lo_b4 -> nac_b2 ; we need nac tile pixel -> lo pixel
    Ai=np.linalg.inv(A); S=np.array([[1,0,x0],[0,1,y0],[0,0,1.0]])
    M=(Ai@S)[:2]
    src=np.nan_to_num(np.asarray(img,np.float32),nan=0)
    out=cv2.warpAffine(src,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP*0,borderValue=0) if False else None
    out=cv2.warpAffine(src,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=0)
    return out
H,W=N.shape
os.makedirs(f'out/tiles_{half}',exist_ok=True)
summary=[]
for y0 in ROWS:
    for x0 in range(0,W-64,TS):
        X0,Y0=max(0,x0-PAD),max(0,y0-PAD); X1,Y1=min(W,x0+TS+PAD),min(H,y0+TS+PAD)
        nac=np.asarray(N[Y0:Y1,X0:X1],np.float32)
        if np.isnan(nac).mean()>0.5: continue
        nac=np.nan_to_num(nac,nan=np.nanmedian(nac))
        n8=to8(lnorm(nac),clip=(1,99))
        layers={}
        for pid,(img,A) in LO.items():
            w=warp_tile(img,A,X0,Y0,X1-X0,Y1-Y0)
            valid=(w>0).astype(np.uint8)
            if valid.mean()<0.3: continue
            wf=np.where(valid>0,w,np.median(w[valid>0]))
            # local SIFT refine
            T,n,_=match(to8(lnorm(wf),clip=(1,99)),n8,ratio=0.8,thr=2.0,clahe=False)
            if T is None or n<15: continue
            w2=cv2.warpAffine(wf,T,(X1-X0,Y1-Y0)); v2=cv2.warpAffine(valid,T,(X1-X0,Y1-Y0),flags=cv2.INTER_NEAREST)
            fl=dis.calc(n8,to8(lnorm(w2),clip=(1,99)),None); fl=cv2.GaussianBlur(fl,(0,0),6)
            gx,gy=np.meshgrid(np.arange(X1-X0,dtype=np.float32),np.arange(Y1-Y0,dtype=np.float32))
            w3=cv2.remap(w2,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR); v3=cv2.remap(v2,gx+fl[...,0],gy+fl[...,1],cv2.INTER_NEAREST)
            v3=cv2.erode(v3,np.ones((9,9),np.uint8))
            # registration quality: NCC of lnorm images
            m=v3>0
            ncc=float(np.corrcoef(lnorm(nac)[m],lnorm(w3)[m])[0,1]) if m.sum()>1000 else 0
            layers[pid]=(w3,v3,n,ncc)
        sl=(slice(y0-Y0,y0-Y0+TS),slice(x0-X0,x0-X0+TS))
        fn=f'out/tiles_{half}/t_{y0}_{x0}.npz'; old=dict(np.load(fn)); old.update({k:v[0][sl].astype(np.float32) for k,v in layers.items()}); old.update({f'{k}_v':v[1][sl] for k,v in layers.items()}); np.savez_compressed(fn,**old)
        if False: np.savez_compressed(fn,nac=nac[sl].astype(np.float32),
            **{f'{k}':v[0][sl].astype(np.float32) for k,v in layers.items()},**{f'{k}_v':v[1][sl] for k,v in layers.items()})
        summary.append(dict(y0=y0,x0=x0,layers={k:(v[2],round(v[3],3)) for k,v in layers.items()}))
        print(y0,x0,{k:(v[2],round(v[3],3)) for k,v in layers.items()},flush=True)
json.dump(summary,open(f'out/tiles_{half}/summary_add_{"_".join(pre_ids)}.json','w'))
