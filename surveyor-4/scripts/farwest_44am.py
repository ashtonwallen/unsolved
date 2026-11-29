"""#187 and #200 (far-west/north single-image evening objects) in the 44 deg morning image M1521794428RC (0.74 m), the
same lighting and camera pass as the Surveyor 6 reference in M1521794428LC (v 0.61, br 1.15). Cross-sun registration by
contrast-magnitude NCC from the session 6 evening->morning prior (-100,-270 m), searched +-WIN m. Session 7."""
import sys, json, numpy as np, cv2
from xlib import *; from darklib import *
def mag2(a): return cv2.GaussianBlur(np.abs(np.log(np.maximum(hp(a,8),0.05))),(0,0),3).astype(np.float32)
def cropr(S,r,c,half,step):
    A,m,mj,d,ls=S; res=m['res']; hy,hx=int(half/ls)+2,int(half/res)+2; r,c=int(round(r)),int(round(c))
    if r-hy<0 or c-hx<0 or r+hy>=A.shape[0] or c+hx>=A.shape[1]: return None
    w=np.nan_to_num(A[r-hy:r+hy+1,c-hx:c+hx+1].astype(np.float32),nan=0); n=int(round(2*half/step))+1
    return cv2.resize(w,(int(round(w.shape[1]*res/step)),int(round(w.shape[0]*ls/step))),interpolation=cv2.INTER_AREA)[:n,:n]
def feat1m(W,y,x,rad=8):
    R=ratio_map(W,1.0); yy,xx,vv=minima(R,1.0,1.2); dd=np.hypot(yy-y,xx-x); s=(dd<=rad)&(yy>=20)&(xx>=20)&(yy<W.shape[0]-20)&(xx<W.shape[1]-20)
    if not s.any(): return None
    i=np.argmin(np.where(s,vv,9)); v=float(vv[i]); an,ar,br,tx=features(R,yy[i],xx[i],1.0,v); return dict(v=round(v,3),ann=round(an,3),area=round(ar,1),br=round(br,3),tex=round(tx,3),dy=int(yy[i]-y),dx=int(xx[i]-x))
T_=150
def tile(W,y,x,half,lab,lo=0.4,hi=1.6):
    ch=W[max(0,y-half):y+half+1,max(0,x-half):x+half+1]; ch=ch/np.median(ch)
    t=cv2.cvtColor(cv2.resize(np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8),(T_,T_),interpolation=cv2.INTER_CUBIC if half<80 else cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,lab,(2,11),0,0.34,(0,255,255),1); return t
WIN=int(sys.argv[1]) if len(sys.argv)>1 else 150
U={x['i']:x for x in json.load(open('../out/soft/dark_evening_single.json'))}; P54={x['k']:x for x in json.load(open('../out/soft/farwest_54pm.json'))}
T=setup('M1521794428RC','ell2'); PADC=600; T=(np.pad(T[0].astype(np.float32),((0,0),(PADC,PADC)),constant_values=np.nan),)+T[1:]  # pad the strip edge (orient cols shifted by PADC)
S6=setup('M1521794428LC','ell2'); r6,c6=orient_rc(S6[1],6474,1447); Z6=cropr(S6,r6,c6,60,0.5)
rows=[np.hstack([tile(Z6,120,120,24,'S6 44 AM 24 m'),np.zeros((T_,3*T_,3),np.uint8)])]
for k in [187,200]:
    x=U[k]; S=setup(x['fid'],x['tag']); We=crop1m(S,x['r'],x['c'],100); pr,pc=inv(T,np.array([x['lat']]),np.array([x['lon']]))
    pr,pc=pr[0]-100/T[4],pc[0]+PADC-270/T[1]['res']; Wt=cropr(T,pr,pc,100+WIN,1.0); Wt=np.where(Wt>0,Wt,np.median(Wt[Wt>0])) if Wt is not None else None
    if Wt is None: print(f'#{k}: outside M1521794428RC (row {pr:.0f}/{T[0].shape[0]}, col {pc:.0f}/{T[0].shape[1]})'); continue
    Rm=cv2.matchTemplate(mag2(Wt),mag2(We),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm); R2=Rm.copy(); R2[max(0,py-10):py+11,max(0,px-10):px+11]=-1
    dy,dx=py-WIN,px-WIN; cy,cx=py+100,px+100; ft=feat1m(Wt,cy,cx,6)
    Zt=cropr(T,pr+dy/T[4],pc+dx/T[1]['res'],60,0.5); Ze=cropr(S,x['r'],x['c'],60,0.5)
    q=P54[k]; T54=setup(q['tgt'],'ell2'); a,b=inv(T54,np.array([x['lat']]),np.array([x['lon']])); Z54=cropr(T54,a[0]+(5+q['off'][0])/T54[4],b[0]+(-410+q['off'][1])/T54[1]['res'],60,0.5)
    print(f"#{k}: 44 AM mag2 ncc {mx:.2f} (2nd {float(R2.max()):.2f}) offset from prior m ({dy},{dx}); features at match {ft}")
    rows.append(np.hstack([tile(Ze,120,120,24,f'#{k} 33 PM'),tile(Z54,120,120,24,'54 PM'),tile(Zt,120,120,24,f'44 AM ncc{mx:.2f}'),tile(Wt,cy,cx,75,'44 AM 150 m',0.6,1.4)]))
    rows.append(np.hstack([tile(We,100,100,75,'33 PM 150 m',0.6,1.4),np.zeros((T_,3*T_,3),np.uint8)]))
cv2.imwrite('../out/soft/farwest_44am.png',np.vstack(rows))
