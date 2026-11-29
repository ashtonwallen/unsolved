"""Far-west single-image evening candidates seen again in the 54 deg EVENING image M119862875LC/RC (0.48 m, session 7).
Same sun side as the 33 deg evening image M137556956, so the usual same-sun NCC registration (prep, +-100 m template)
works. The image was dropped from the full search because it is too noisy for an automatic rule (>1000 spots/km2), but
for checking named candidates a sharper, same-side view tells boulder (lit west face, shadow east) from crater (dark
west half, lit east wall) from a compact dark blob. Thresholds are not calibrated for 54 deg (no S6 image at that sun);
feature values are reported for comparison only."""
import json, numpy as np, cv2
from xlib import *; from darklib import *
def cropr(S,r,c,half,step):
    A,m,mj,d,ls=S; res=m['res']; hy,hx=int(half/ls)+2,int(half/res)+2; r,c=int(round(r)),int(round(c))
    if r-hy<0 or c-hx<0 or r+hy>=A.shape[0] or c+hx>=A.shape[1]: return None
    w=np.nan_to_num(A[r-hy:r+hy+1,c-hx:c+hx+1].astype(np.float32),nan=0); n=int(round(2*half/step))+1
    return cv2.resize(w,(int(round(w.shape[1]*res/step)),int(round(w.shape[0]*ls/step))),interpolation=cv2.INTER_AREA)[:n,:n]
def feat1m(W,y,x,rad=8):
    R=ratio_map(W,1.0); yy,xx,vv=minima(R,1.0,1.2); dd=np.hypot(yy-y,xx-x); s=(dd<=rad)&(yy>=20)&(xx>=20)&(yy<W.shape[0]-20)&(xx<W.shape[1]-20)
    if not s.any(): return None
    i=np.argmin(np.where(s,vv,9)); v=float(vv[i]); an,ar,br,tx=features(R,yy[i],xx[i],1.0,v); return dict(v=round(v,3),ann=round(an,3),area=round(ar,1),br=round(br,3),tex=round(tx,3),dy=int(yy[i]-y),dx=int(xx[i]-x))
U={x['i']:x for x in json.load(open('../out/soft/dark_evening_single.json'))}; WATCH=[0,3,11,15,16,40,52,61,71,105,132,133,147,187,200]
TG={t:setup(t,'ell2') for t in ['M119862875LC','M119862875RC']}; EV={}; WIN=int(sys.argv[1]) if len(sys.argv)>1 else 450
SH=[float(v) for v in sys.argv[2].split(',')] if len(sys.argv)>2 else (0.0,0.0)
T_=150; rows=[]; out=[]
def tile(W,y,x,half,lab,lo=0.4,hi=1.6):
    ch=W[max(0,y-half):y+half+1,max(0,x-half):x+half+1]; ch=ch/np.median(ch)
    t=cv2.cvtColor(cv2.resize(np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8),(T_,T_),interpolation=cv2.INTER_CUBIC if half<80 else cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,lab,(2,11),0,0.34,(0,255,255),1); return t
S6=setup('M152885739LC','s6w'); r6,c6=orient_rc(S6[1],1976,2910); W6=cropr(S6,r6,c6,40,0.5)
rows.append(np.hstack([tile(W6,80,80,24,'S6 33 PM 24 m'),np.zeros((T_,3*T_,3),np.uint8)]))
for k in WATCH:
    x=U[k]; S=EV.setdefault(x['fid'],setup(x['fid'],x['tag'])); We=crop1m(S,x['r'],x['c'],100)
    for t,T in TG.items():
        pr,pc=inv(T,np.array([x['lat']]),np.array([x['lon']])); pr,pc=pr[0]+SH[0]/T[4],pc[0]+SH[1]/T[1]['res']; Wt=crop1m(T,pr,pc,100+WIN)
        if Wt is not None: break
    if We is None or Wt is None: print(f'#{k} not covered at 54 deg'); continue
    Rm=cv2.matchTemplate(prep(Wt),prep(We),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm); R2=Rm.copy(); R2[max(0,py-10):py+11,max(0,px-10):px+11]=-1
    dy,dx=py-WIN,px-WIN; cy,cx=py+100,px+100; fe=feat1m(We,100,100,4); ft=feat1m(Wt,cy,cx,4)
    # native-resolution (0.5 m) tiles at the matched spot
    ty,tx=pr+dy/T[4],pc+dx/T[1]['res']; Ze=cropr(S,x['r'],x['c'],60,0.5); Zt=cropr(T,ty,tx,60,0.5)
    print(f"#{k} {x['lat']} {x['lon']} in {t}: ncc {mx:.2f} (2nd {float(R2.max()):.2f}) offset m ({dy},{dx}); 33 PM {fe}; 54 PM {ft}")
    out.append(dict(k=k,tgt=t,ncc=round(mx,3),ncc2=round(float(R2.max()),3),off=(dy,dx),f33=fe,f54=ft))
    rows.append(np.hstack([tile(Ze,120,120,24,f'#{k} 33 PM 24 m'),tile(Zt,120,120,24,f'54 PM ncc{mx:.2f}'),tile(We,100,100,75,'33 PM 150 m',0.6,1.4),tile(Wt,cy,cx,75,'54 PM 150 m',0.6,1.4)]))
json.dump(out,open('../out/soft/farwest_54pm.json','w'),indent=1)
for i in range(0,len(rows),8): cv2.imwrite(f'../out/soft/farwest_54pm_{i//8}.png',np.vstack(rows[i:i+8]))
