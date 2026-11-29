"""30 m close-ups: Surveyor 6, boulder A, and hits #2 #14 #1 at 81/44/31/26 deg; peak brightness within 10 m."""
import numpy as np, cv2
from softlib import *
ROWS={'Surveyor 6':[('M131657295LC','s6m',2474,3463),('M1521794428LC','ab6',992,1447),('M1376461005LC','ab6',1183,1385),('M1463249421RC','ab6',1050,1433)],
 'A (boulder)':[('M131657295RC','ell',13354,2115),('M1521794428LC','ab6',5162,3843),('M1376461005LC','ab6',5633,3752),('M1463249421RC','ab6',5036,3658)],
 '#2':[('M131657295RC','ell2',5534,1186),('M1521794428LC','ab6',4140,3239),('M1376461005LC','ab6',4541,3154),('M1463249421RC','ab6',4057,3098)],
 '#14':[('M131657295RC','ell2',6242,3229),('M1521794428LC','ab6',3528,4296),('M1376461005LC','ab6',3931,4281),('M1463249421RC','ab6',3479,4108)],
 '#1':[('M131657295RC','ell2',17108,4485),('M1521794428LC','n',1937,4215),None,None]}
LAB=['81','44','31','26']; M=30; T=180; cache={}
def get(fid,tag):
    if (fid,tag) not in cache: cache[fid,tag]=load(fid,tag)
    return cache[fid,tag]
out=[]
for name,cells in ROWS.items():
    tiles=[]; pks=[]
    for j,c in enumerate(cells):
        if c is None: t=np.zeros((T,T,3),np.uint8); tiles.append(t); continue
        A,m=get(c[0],c[1]); r,cc=orient_rc(m,c[2],c[3]); h=int(M/2/m['res']); ch=A[r-h:r+h,cc-h:cc+h]
        bg=np.nanmedian(A[r-120:r+120,cc-120:cc+120]); ch=ch/bg
        k=int(10/m['res']); sm=cv2.blur(np.nan_to_num(ch,nan=1),(3,3)); pk=float(sm[h-k:h+k,h-k:h+k].max()); pks.append(pk)
        lo,hi=(0.3,3.0) if j==0 else (0.7,1.4)
        t=np.clip((np.nan_to_num(ch,nan=1)-lo)/(hi-lo)*255,0,255).astype(np.uint8)
        t=cv2.cvtColor(cv2.resize(t,(T,T),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        cv2.circle(t,(T//2,T//2),int(T/3),(0,0,255),1)
        cv2.putText(t,f'{name} {LAB[j]} deg',(3,13),0,0.38,(0,255,255),1); cv2.putText(t,f'peak {pk:.2f}',(3,T-5),0,0.38,(0,255,255),1); tiles.append(t)
    print(name,'peaks (81,44,31,26):',[round(p,2) for p in pks])
    out.append(np.hstack(tiles))
cv2.imwrite('../out/soft/hits_ell2_zoom.png',np.vstack(out))
