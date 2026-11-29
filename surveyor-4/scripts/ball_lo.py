"""Session 8: check bright-halo candidates near the ballistic estimate against 1966 (LO2) and Aug 1967 (LO5) frames.
1) locate each candidate in the 2026 NAC M1537000357 b2 mosaic (Lf/Rf, 58.7 deg, ~1.56 m, rows increase northward) by NCC
   of a 300 m chip from the aligned 44 deg grid image; 2) warp each LO frame (b4) into that NAC window with the session 1
   browse-tie affine, refine locally by SIFT (as tiles.py); 3) montage 120 m chips, north up.
usage: ball_lo.py idx,idx,... out_name"""
import sys, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from feat import to8, match
C=json.load(open('out/ball/cands_bright.json'))['halo']; IDX=[int(i) for i in sys.argv[1].split(',')]; OUT=sys.argv[2]
HALF=2300; G=json.load(open('data/lo_to_nac_b8.json')); BR=10.11/4
def A3(T): return np.vstack([np.array(T),[0,0,1]])
def b4_to_b2(T8): return np.diag([4,4,1.0])@A3(T8)@np.diag([1/BR,1/BR,1.0])
NAC={h:np.load(f'data/nac/{h}_b2.npy',mmap_mode='r') for h in ['Lf','Rf']}
G44=np.load('out/ball/M1521794428LC_reg.npy'); G26=np.load('out/ball/M1463249421RC.npy')
PX=1.56  # m per b2 px (0.78 m NAC binned 2)
def lnorm(a,s=20):
    m=cv2.GaussianBlur(a,(0,0),s); v=cv2.GaussianBlur(a*a,(0,0),s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
sys.path.insert(0,'scripts'); from geo import ll_to_lf
def locate(c):
    t=G44[c['y']-150:c['y']+151,c['x']-150:c['x']+151]; t=np.nan_to_num(t,nan=np.nanmedian(t)).astype(np.float32)
    t=cv2.resize(t,None,fx=1/PX,fy=1/PX,interpolation=cv2.INTER_AREA)[::-1]   # to b2 scale, rows northward
    cx,ry=ll_to_lf(c['lat'],c['lon']); y=int(4*ry); best=None
    for h in ['Lf','Rf']:
        N=NAC[h]; y0,y1=max(0,y-450),min(N.shape[0],y+450); W=np.asarray(N[y0:y1],np.float32); W=np.nan_to_num(W,nan=np.nanmedian(W))
        if W.shape[0]<t.shape[0]+10: continue
        M=cv2.matchTemplate(lnorm(W,8).astype(np.float32),lnorm(t,8).astype(np.float32),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(M)
        if best is None or mx>best[0]: best=(mx,h,y0+py+t.shape[0]//2,px+t.shape[1]//2)
    return best
rows=[]; T=150; Rm=40  # chip half-size in b2 px (~62 m)
def chip(a,lab):
    a=np.asarray(a,np.float32)
    if a.size==0 or (a>0).mean()<0.6: z=np.zeros((T,T,3),np.uint8); cv2.putText(z,lab+' n/a',(2,11),0,0.34,(0,255,255),1); return z
    lo,hi=np.percentile(a[a>0],[1,99]); u=(np.clip((a-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
    u=cv2.cvtColor(cv2.resize(u,(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); cv2.putText(u,lab,(2,11),0,0.34,(0,255,255),1); return u
LOC={}
for i in IDX:
    c=C[i]; q,h,yc,xc=locate(c); N=NAC[h]; X0,Y0=max(0,xc-200),max(0,yc-200); X1,Y1=min(N.shape[1],xc+200),min(N.shape[0],yc+200)
    nac=np.nan_to_num(np.asarray(N[Y0:Y1,X0:X1],np.float32),nan=0); n8=to8(lnorm(np.where(nac>0,nac,np.median(nac))),clip=(1,99))
    cy,cx=yc-Y0,xc-X0; ims=[chip(G26[c['y']-62:c['y']+63,c['x']-62:c['x']+63],f'#{i} 26 AM {c["dist_m"]}m'),chip(nac[cy-Rm:cy+Rm,cx-Rm:cx+Rm][::-1],f'NAC 59 ncc{q:.2f} {h}')]
    info={}
    for pid in ['2121_H2','2121_H3','2113_H1','5114_H3']:
        k=f'{pid}|{h}'
        if k not in G or G[k]['n']<6: ims.append(chip(np.zeros(1),pid)); continue
        img=np.load(f'data/lo/FRAME_{pid}_b4.npy',mmap_mode='r'); A=b4_to_b2(G[k]['T']); Ai=np.linalg.inv(A)@np.array([[1,0,X0],[0,1,Y0],[0,0,1.0]])
        w=cv2.warpAffine(np.nan_to_num(np.asarray(img,np.float32),nan=0),Ai[:2],(X1-X0,Y1-Y0),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=0)
        if (w[cy-Rm:cy+Rm,cx-Rm:cx+Rm]>0).mean()<0.6: ims.append(chip(np.zeros(1),pid)); info[pid]='outside'; continue
        v=w>0; wf=np.where(v,w,np.median(w[v])); Tm,n,_=match(to8(lnorm(wf),clip=(1,99)),n8,ratio=0.8,thr=2.0,clahe=False)
        if Tm is not None and n>=12: wf=cv2.warpAffine(wf,Tm,(X1-X0,Y1-Y0)); info[pid]=f'sift {n}'
        else: info[pid]=f'browse-tie only ({n})'
        ims.append(chip(wf[cy-Rm:cy+Rm,cx-Rm:cx+Rm][::-1],f'{pid} {info[pid]}'))
    print(i,c['lat'],c['lon'],c['dist_m'],'m | nac',h,round(q,2),(yc,xc),info); LOC[i]=dict(h=h,y=int(yc),x=int(xc),ncc=round(float(q),3),lo=info)
    rows.append(np.hstack(ims))
cv2.imwrite(f'out/ball/{OUT}.png',np.vstack(rows)); json.dump(LOC,open(f'out/ball/{OUT}.json','w'),indent=1)
