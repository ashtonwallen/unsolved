"""Session 8: register Lunar Orbiter frames (1966 LO2 H, Aug 1967 LO5 5114_H3; b4 arrays) directly to the aligned 1 m grid
(44 deg AM image M1521794428LC_reg, which is closest in lighting to LO's 60-70 deg morning sun) by SIFT + RANSAC affine at
2.4 m, then warp each frame onto the 1 m grid. Saves out/ball/LO_{pid}.npy (NaN outside) and prints coverage of the 2 km circle."""
import sys, numpy as np, cv2
sys.path.insert(0,'scripts')
from feat import to8, match
FLIP=len(sys.argv)>1 and sys.argv[1]=='flip'; HALF=2300; G=np.load('out/ball/M1350627996LC_reg.npy'); G26=np.load('out/ball/M1521794428LC_reg.npy')
ref=np.where(np.isfinite(G),G,np.where(np.isfinite(G26),G26,np.nan)); ref=np.nan_to_num(ref,nan=np.nanmedian(ref)).astype(np.float32)
S=2.4; r8=to8(cv2.resize(ref,None,fx=1/S,fy=1/S,interpolation=cv2.INTER_AREA),clip=(1,99),hp=40)
yy,xx=np.mgrid[:2*HALF+1,:2*HALF+1]; circ=np.hypot(yy-HALF,xx-HALF)<=2000
for pid,px in [('2121_H2',1.19),('2121_H3',1.19),('2113_H1',1.13),('5114_H3',2.4)]:
    L=np.load(f'data/lo/FRAME_{pid}_b4.npy',mmap_mode='r'); L=np.ascontiguousarray(np.asarray(L)[:,::-1]) if FLIP else L; f=px/S; Ls=cv2.resize(np.nan_to_num(np.asarray(L,np.float32),nan=0),None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    l8=to8(np.where(Ls>0,Ls,np.median(Ls[Ls>0])),clip=(1,99),hp=40/1)
    T,n,_=match(l8,r8,ratio=0.8,thr=3.0,clahe=True)
    if T is None or n<15: print(pid,'no registration, inliers',n); continue
    # T maps LO(scaled) px -> grid px at 2.4 m. Compose to LO b4 px -> grid 1 m px
    A=np.diag([S,S,1.0])@np.vstack([T,[0,0,1]])@np.diag([f,f,1.0]); sc=np.sqrt(abs(np.linalg.det(A[:2,:2])))
    W=cv2.warpAffine(np.nan_to_num(np.asarray(L,np.float32),nan=0),A[:2],(2*HALF+1,2*HALF+1),flags=cv2.INTER_LINEAR,borderValue=0); W[W<=0]=np.nan
    np.save(f'out/ball/LO_{pid}.npy',W.astype(np.float32)); cov=np.isfinite(W)[circ].mean()
    print(pid,'SIFT inliers',n,'scale m/px',round(px/sc*px,3) if False else round(1/sc*1.0*1,3),'(LO b4 px in grid m:',round(sc,2),') circle coverage',f'{cov:.0%}')
