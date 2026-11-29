"""Session 8: albedo-anomaly search around the ballistic estimate. A patch that is dark (or bright) in BOTH morning (26/31 deg)
and evening (35 deg) high-sun light is an albedo feature, not slope shading (shading flips with sun side). Stooke (2015):
Surveyor retro-rocket impacts show as dark disturbed surface best seen at high sun. Two scales: compact (sigma 2 m, bg 60 m)
and halo (sigma 7 m, bg 200 m). Score = min over AM-mean and PM of the anomaly (log units). Output out/ball/cands_*.json."""
import json, sys, numpy as np, cv2
SIGN=sys.argv[1] if len(sys.argv)>1 else 'dark'   # 'dark' or 'bright'
LA0,LO0,KM,HALF=0.454,358.53,30.32,2300
L={k:np.load(f'../out/ball/{k}.npy') for k in ['M1463249421RC']}
for k in ['M1376461005LC','M1356497185RC','M1521794428LC']: L[k]=np.load(f'../out/ball/{k}_reg.npy')
def anom(a,sg,bg):
    v=np.isfinite(a); m=np.nanmedian(a); x=np.log(np.where(v,a,m)/m).astype(np.float32)
    s=cv2.GaussianBlur(x,(0,0),sg); d=4; b=cv2.resize(x,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA)
    k=int(bg/d)|1; u=np.clip((b+1)*127,0,255).astype(np.uint8); B=cv2.medianBlur(u,min(k,255)).astype(np.float32)/127-1
    B=cv2.resize(B,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR); o=s-B
    vv=cv2.erode(v.astype(np.uint8),np.ones((int(2*bg/3)|1,)*2,np.uint8))>0; o[~vv]=np.nan; return o*(-1 if SIGN=='dark' else 1)
out={}
# v2: band-pass (anomaly at sg minus anomaly at 3*sg) keeps patches of ~2*sg..6*sg m; symmetry penalty = local rms of
# (AM - PM) over a 6*sg window (slope shading flips between morning and evening, albedo does not)
for name,sg,bg in [('compact',1.5,60),('halo',6.0,200)]:
    A={k:anom(v,sg,bg)-anom(v,3*sg,bg) for k,v in L.items()}
    am=np.nanmean(np.stack([A['M1463249421RC'],A['M1376461005LC']]),0); pm=A['M1356497185RC']
    D=np.nan_to_num(am-pm); sym=np.sqrt(cv2.blur(D*D,(int(6*sg)|1,)*2))
    S=np.fmin(am,pm)-sym; S[~(np.isfinite(am)&np.isfinite(pm))]=np.nan; Sz=np.nan_to_num(S,nan=-9)
    mx=cv2.dilate(Sz,np.ones((int(6*sg)|1,)*2,np.float32)); pk=(Sz==mx)&(Sz>0.005); yy,xx=np.nonzero(pk); sc=Sz[yy,xx]; o=np.argsort(-sc)
    area=np.isfinite(S).sum()/1e6
    q=np.quantile(sc,[0.5,0.9,0.99]) if len(sc) else []
    print(name,'searchable km2',round(area,2),'peaks',len(sc),'score quantiles 50/90/99%',np.round(q,3),'top',np.round(sc[o[:8]],3))
    L_=[]
    for i in o[:60]:
        y,x=int(yy[i]),int(xx[i]); E,N=x-HALF,HALF-y
        L_.append(dict(y=y,x=x,score=round(float(sc[i]),3),sym=round(float(sym[y,x]),3),am=round(float(am[y,x]),3),pm=round(float(pm[y,x]),3),a44=round(float(A['M1521794428LC'][y,x]),3) if np.isfinite(A['M1521794428LC'][y,x]) else None,
                      lat=round(LA0+N/1000/KM,4),lon=round(LO0+E/1000/KM,4),dist_m=int(np.hypot(E,N))))
    out[name]=L_
json.dump(out,open(f'../out/ball/cands_{SIGN}.json','w'),indent=1)
# S6 sanity: S6 at 0.4742 N 358.5725 E (LROC frame); report nearest candidates
E6,N6=(358.5725-LO0)*KM*1000,(0.4742-LA0)*KM*1000
for name in out:
    d=[(int(np.hypot(c['x']-HALF-E6,HALF-c['y']-N6)),r,c['score']) for r,c in enumerate(out[name])]; d.sort(); print(name,'nearest to S6 (dist m, rank, score):',d[:3])
