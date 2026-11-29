"""Far-west single-image evening candidates checked in the 52 deg morning image M1363543947RC (session 7).
Everything is measured on 1 m/px square crops (xlib.crop1m with SCALE fixes). Position: evening -> 52 deg offset chained
via M190608838RC (evening->2012 +100,-345 m; 2012->52 deg -267,+80 m), refined by contrast-magnitude NCC within +-60 m.
Calibration: the real Surveyor 6 from M190608838LC (44 deg AM, 2012, confirmed) resampled to the 52 deg image's 1.3 m
along-track sampling and inserted at 300 random spots of the 52 deg strip. (The S6 match found in M1508927725LC at 58 deg
shows no dark spot, v 0.95, so it is probably a wrong match and is not used.)"""
import json, numpy as np, cv2
from xlib import *; from darklib import *
def mag2(a): return cv2.GaussianBlur(np.abs(np.log(np.maximum(hp(a,8),0.05))),(0,0),3).astype(np.float32)
T=setup('M1363543947RC','ell2'); A,m,mj,d,ls=T
def feat1m(W,y,x,rad=8):
    R=ratio_map(W,1.0); yy,xx,vv=minima(R,1.0,1.2); dd=np.hypot(yy-y,xx-x); s=(dd<=rad)&(yy>=20)&(xx>=20)&(yy<W.shape[0]-20)&(xx<W.shape[1]-20)
    if not s.any(): return None
    i=np.argmin(np.where(s,vv,9)); v=float(vv[i]); an,ar,br,tx=features(R,yy[i],xx[i],1.0,v); return dict(v=round(v,3),ann=round(an,3),area=round(ar,1),br=round(br,3),tex=round(tx,3),y=int(yy[i]),x=int(xx[i]))
# --- S6 references on 1 m crops
REF={'S6 58 AM':(setup('M1508927725LC','s6'),1949,1288,False),'S6 44 AM 2012':(setup('M190608838LC','ell2'),9067,1269,True),'S6 44 AM 2025':(setup('M1521794428LC','ell2'),6474,1447,True),'S6 33 PM':(setup('M152885739LC','s6w'),1976,2910,True)}
refs={}
for k,(S,r,c,raw) in REF.items():
    if raw: r,c=orient_rc(S[1],r,c)
    W=crop1m(S,r,c,60); f=feat1m(W,60,60,6); refs[k]=(W,f); print(k,f)
# --- injection calibration (58 deg S6 chip, 1 m) into the 52 deg strip
W6,f6=refs['S6 44 AM 2012']; chip=W6[f6['y']-10:f6['y']+11,f6['x']-10:f6['x']+11]/np.median(W6); chip=cv2.resize(cv2.resize(chip.astype(np.float32),(21,int(round(21/1.31))),interpolation=cv2.INTER_AREA),(21,21),interpolation=cv2.INTER_LINEAR); n=21; yy,xx=np.mgrid[:n,:n]; rr=np.hypot(yy-10,xx-10)
w=np.clip((8-rr)/4,0,1); w=0.5-0.5*np.cos(np.pi*w); F=1+(chip-1)*w
rng=np.random.default_rng(3); inj=[]
while len(inj)<300:
    r=int(rng.integers(400,A.shape[0]-400)); c=int(rng.integers(300,A.shape[1]-300)); W=crop1m(T,r,c,60)
    if W is None or not (W>0).all(): continue
    W=W.copy(); W[50:71,50:71]*=F; f=feat1m(W,60,60,3); inj.append(f if f else dict(v=np.nan,br=np.nan,tex=np.nan,ann=np.nan,area=np.nan))
I={k:np.array([f[k] for f in inj],float) for k in ['v','br','tex','ann','area']}
th=dict(v=np.nanquantile(I['v'],0.98)+0.05,br=np.nanquantile(I['br'],0.98),tex=np.nanquantile(I['tex'],0.98))
ok=lambda f: f is not None and f['v']<=th['v'] and f['br']<=th['br'] and f['tex']<=th['tex'] and f['ann']>=0.92 and f['area']<=30
rec=np.mean([ok(f) for f in inj]); print('52 deg thresholds',{k:round(v,3) for k,v in th.items()},'recovery of inserted S6',round(rec,2),'| injected v quartiles',np.nanpercentile(I['v'],[25,50,75]).round(3))
# false-alarm density of S6-like spots on 1 m crops of the far-west 52 deg strip
fa=[];
for _ in range(60):
    r=int(rng.integers(400,A.shape[0]-400)); c=int(rng.integers(300,A.shape[1]-300)); W=crop1m(T,r,c,60)
    if W is None: continue
    R=ratio_map(W,1.0); yy,xx,vv=minima(R,1.0,th['v']); s=(yy>=40)&(xx>=40)&(yy<81)&(xx<81); nn=0
    for y_,x_,v_ in zip(yy[s],xx[s],vv[s]):
        an,ar,br,tx=features(R,y_,x_,1.0,v_); nn+=int(br<=th['br'] and tx<=th['tex'] and an>=0.92 and ar<=30)
    fa.append(nn/(41*41/1e6))
print('S6-like spots per km2 in the 52 deg image:',round(float(np.mean(fa)),1))
# --- candidates
U={x['i']:x for x in json.load(open('../out/soft/dark_evening_single.json'))}; WATCH=[0,3,11,15,16,40,52,61,71,105,132,133,147,187,200]
SH=(100-267,-345+80); rows=[]; T_=150; res_out=[]
def tile(W,y,x,half,lab,lo=0.4,hi=1.6):
    ch=W[max(0,y-half):y+half+1,max(0,x-half):x+half+1]/np.median(W); t=cv2.cvtColor(cv2.resize(np.clip((ch-lo)/(hi-lo)*255,0,255).astype(np.uint8),(T_,T_),interpolation=cv2.INTER_NEAREST if half<40 else cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
    cv2.putText(t,lab,(2,11),0,0.34,(0,255,255),1); return t
top=[tile(refs[k][0],refs[k][1]['y'],refs[k][1]['x'],12,k) for k in REF]+[np.zeros((T_,T_,3),np.uint8)]; rows.append(np.hstack(top))
EV={}
for k in WATCH:
    x=U[k]; S=EV.setdefault(x['fid'],setup(x['fid'],x['tag'])); We=crop1m(S,x['r'],x['c'],100); pr,pc=inv(T,np.array([x['lat']]),np.array([x['lon']]))
    pr,pc=pr[0]+SH[0]/ls,pc[0]+SH[1]/m['res']; Wt=crop1m(T,pr,pc,160)
    if We is None or Wt is None: print(k,'outside 52 deg strip'); continue
    Rm=cv2.matchTemplate(mag2(Wt),mag2(We),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm); R2=Rm.copy(); R2[max(0,py-10):py+11,max(0,px-10):px+11]=-1
    cy,cx=py+100,px+100; f=feat1m(Wt,cy,cx,8)
    R=ratio_map(Wt,1.0); yy,xx,vv=minima(R,1.0,th['v']); near=0
    for y_,x_,v_ in zip(yy,xx,vv):
        if np.hypot(y_-160,x_-160)<=60 and 20<=y_<Wt.shape[0]-20 and 20<=x_<Wt.shape[1]-20:
            an,ar,br,tx=features(R,y_,x_,1.0,v_); near+=int(br<=th['br'] and tx<=th['tex'] and an>=0.92 and ar<=30)
    fe=feat1m(We,100,100,4)
    print(f"#{k} {x['lat']} {x['lon']}: mag2 ncc {mx:.2f} (2nd {float(R2.max()):.2f}) offset-from-prediction m ({py-60},{px-60}); evening spot {fe and fe['v']}; at 52 deg: {f}; S6-like at match: {ok(f)}; S6-like spots within 60 m of prediction: {near}")
    res_out.append(dict(k=k,lat=x['lat'],lon=x['lon'],ncc=round(mx,3),ncc2=round(float(R2.max()),3),f52=f,s6like=bool(ok(f)),near=near))
    rows.append(np.hstack([tile(We,100,100,12,f'#{k} 33 PM'),tile(We,100,100,75,'33 PM 150 m',0.6,1.4),tile(Wt,cy,cx,12,f'52 AM ncc{mx:.2f}'),tile(Wt,cy,cx,75,'52 AM 150 m',0.6,1.4),np.zeros((T_,T_,3),np.uint8)]))
json.dump(dict(thresholds={k:float(v) for k,v in th.items()},recovery=float(rec),fa_per_km2=float(np.mean(fa)),cands=res_out),open('../out/soft/farwest_52.json','w'),indent=1)
for i in range(0,len(rows),8): cv2.imwrite(f'../out/soft/farwest_52_{i//8}.png',np.vstack(rows[i:i+8]))
