"""Session 8: align each gridded image (out/ball/*.npy) to the 26 deg morning reference M1463249421RC with an affine
transform fitted (RANSAC) to tile NCC matches. High-sun images are dominated by albedo, so log high-pass NCC works across
morning/evening; contrast-magnitude (mag2) is used as a fallback score. Writes out/ball/{FID}_reg.npy."""
import numpy as np, cv2
from softlib import hp
import sys
REF=sys.argv[1] if len(sys.argv)>1 else 'M1463249421RC'; OTH=sys.argv[2].split(',') if len(sys.argv)>2 else ['M1376461005LC','M1356497185RC','M1521794428LC','M190608838LC','M152885739LC']
def P(a,ds=2):
    a=np.where(np.isfinite(a),a,np.nanmedian(a)).astype(np.float32); a=cv2.resize(a,None,fx=1/ds,fy=1/ds,interpolation=cv2.INTER_AREA)
    return np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(a,15),(0,0),0.7),0.05)),-0.3,0.3).astype(np.float32)
Rf=np.load(f'../out/ball/{REF}.npy' if REF=='M1463249421RC' else f'../out/ball/{REF}_reg.npy'); vr=np.isfinite(Rf); Pr=P(Rf); n=Rf.shape[0]; ds=2
for f in OTH:
    O=np.load(f'../out/ball/{f}.npy'); vo=np.isfinite(O); Po=P(O); src=[]; dst=[]; sc=[]
    for cy in range(300,n-300,300):
        for cx in range(300,n-300,300):
            if not vr[cy-100:cy+100,cx-100:cx+100].all(): continue
            t=Pr[(cy-100)//ds:(cy+100)//ds,(cx-100)//ds:(cx+100)//ds]; W=450
            y0,y1,x0,x1=max(0,cy-W),min(n,cy+W),max(0,cx-W),min(n,cx+W)
            if vo[y0:y1:8,x0:x1:8].mean()<0.6: continue
            M=cv2.matchTemplate(Po[y0//ds:y1//ds,x0//ds:x1//ds],t,cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(M)
            M2=M.copy(); M2[max(0,py-8):py+9,max(0,px-8):px+9]=-1
            if mx<0.25 or mx<1.3*M2.max(): continue
            src.append((x0+px*ds+100,y0+py*ds+100)); dst.append((cx,cy)); sc.append(mx)
    if len(src)<6: print(f,'too few matches',len(src)); continue
    A,inl=cv2.estimateAffine2D(np.float32(src),np.float32(dst),ransacReprojThreshold=4); inl=inl.ravel().astype(bool)
    res=np.hypot(*(cv2.transform(np.float32(src)[None],A)[0]-np.float32(dst)).T)
    print(f,'tiles',len(src),'inliers',inl.sum(),'median ncc',round(float(np.median(sc)),2),'resid m',round(float(np.median(res[inl])),1),'shift m',A[:,2].round(0),'lin',A[:,:2].round(3).ravel())
    import json,os; J=json.load(open('../out/ball/affines.json')) if os.path.exists('../out/ball/affines.json') else {}; J[f]=A.tolist(); json.dump(J,open('../out/ball/affines.json','w'))
    Wp=cv2.warpAffine(np.nan_to_num(O,nan=0),A,(n,n),flags=cv2.INTER_LINEAR,borderValue=0); Wp[Wp<=0]=np.nan; np.save(f'../out/ball/{f}_reg.npy',Wp)
