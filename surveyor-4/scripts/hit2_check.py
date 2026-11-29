"""Hit #2 re-check (session 5): positions chained 81->74->44->31/26 (same-sun steps) vs the direct 81->44 match.
Peak brightness within 10 m, darkest 3x3 spot within 8 m (and how many spots per km2 nearby are as dark); 30 m close-ups."""
import numpy as np, cv2
from softlib import *
ROWS={'Surveyor 6':[('M131657295LC','s6m',2474,3463),None,('M1521794428LC','ab6',992,1447),('M1376461005LC','ab6',1183,1385),('M1463249421RC','ab6',1050,1433)],
 '#2 direct':[('M131657295RC','ell2',5534,1186),None,('M1521794428LC','ab6',4140,3239),('M1376461005LC','ab6',4541,3154),('M1463249421RC','ab6',4057,3098)],
 '#2 chained':[('M131657295RC','ell2',5534,1186),('M1350627996LC','ell',8932,870),('M1521794428LC','ab6',4133,3212),('M1376461005LC','ab6',4534,3126),('M1463249421RC','ab6',4050,3073)],
 '#14 chained':[('M131657295RC','ell2',6242,3229),('M1350627996LC','ell',8421,1847),('M1521794428LC','ab6',3528,4296),('M1376461005LC','ab6',3931,4281),('M1463249421RC','ab6',3479,4108)]}
LAB=['81','74','44','31','26']; M=30; T=160; cache={}
def get(fid,tag):
    if (fid,tag) not in cache: cache[fid,tag]=load(fid,tag)
    return cache[fid,tag]
out=[]
for name,cells in ROWS.items():
    tiles=[]; txt=[]
    for j,c in enumerate(cells):
        if c is None: tiles.append(np.zeros((T,T,3),np.uint8)); continue
        A,m=get(c[0],c[1]); r,cc=orient_rc(m,c[2],c[3]); V=np.nan_to_num(A,nan=np.nanmedian(A))
        h=int(M/2/m['res']); bg=np.median(V[r-120:r+120,cc-120:cc+120]); ch=V[r-h:r+h,cc-h:cc+h]/bg
        k=int(10/m['res']); pk=float(cv2.blur(ch,(3,3))[h-k:h+k,h-k:h+k].max())
        y0,x0=max(0,r-700),max(0,cc-700); S=V[y0:r+700,x0:cc+700]
        R=cv2.blur(S,(3,3))/np.maximum(cv2.medianBlur(np.clip(S/S.max()*255,0,255).astype(np.uint8),61).astype(np.float32)/255*S.max(),1e-6)
        k8=int(8/m['res']); yy,xx=r-y0,cc-x0; mn=float(R[yy-k8:yy+k8,xx-k8:xx+k8].min())
        mnf=cv2.erode(R,np.ones((9,9),np.uint8)); vals=R[(R==mnf)&(R<0.95)]; dens=(vals<=mn).sum()/(R.size*m['res']**2/1e6)
        if j>=2: txt.append(f"{LAB[j]}: peak {pk:.2f} dark {mn:.2f} ({dens:.0f}/km2)")
        lo,hi=(0.3,3.0) if j<2 else (0.7,1.4)
        t=np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8); t=cv2.cvtColor(cv2.resize(t,(T,T),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        cv2.circle(t,(T//2,T//2),int(T/3),(0,0,255),1); cv2.putText(t,f'{name} {LAB[j]}',(3,13),0,0.38,(0,255,255),1); tiles.append(t)
    print(name.ljust(12),' | '.join(txt)); out.append(np.hstack(tiles))
cv2.imwrite('../out/soft/hit2_check.png',np.vstack(out))
