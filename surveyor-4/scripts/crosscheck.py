"""crosscheck.py CANDS.json OUT.json TGT:TAG ...: for each dark-spot candidate, find it in each target strip
(geometric prediction, then NCC at 1 m/px of a +-100 m template in a +-250 m window, square-pixel resampling)
and measure the darkest spot within 5 m of the match with the darkscan features, against the target's
injection-based thresholds (q 0.98, DV 0.05). All frames used here are morning (same sun side)."""
import sys, json, numpy as np, cv2
from softlib import *; from darklib import *
IDX={d['id']:d for d in json.load(open('../data/nac_index.json'))}
import os; SH=[float(v) for v in os.environ.get('SHIFT','0,0').split(',')]  # metres (down,right) added to the geometric prediction in every target
def mag2(a): return cv2.GaussianBlur(np.abs(np.log(np.maximum(hp(a,8),0.05))),(0,0),3).astype(np.float32)
if os.environ.get('PREP')=='mag2': prep=mag2  # lighting-independent contrast magnitude, for evening <-> morning
WIN=int(os.environ.get('WIN',250))  # target window half-width, m (search = WIN-100)
C=json.load(open(sys.argv[1])); OUT=sys.argv[2]; TG=[a.split(':') for a in sys.argv[3:]]; Q,DV=0.98,0.05
def setup(fid,tag):
    A,m=load(fid,tag); mj=json.load(open(f'../data/nac_soft/{fid}_{tag}.json')); d=IDX[fid]; ls=line_scale(d,mj); return A,m,mj,d,ls
def geo(S,r,c):
    A,m,mj,d,ls=S; rr,cc=unorient_rc(m,np.asarray(r,float),np.asarray(c,float)); la,lo=rawgeo(d,mj,rr,cc); return np.asarray(la,float),np.asarray(lo,float)
def inv(S,la,lo):
    A=S[0]; r=np.full(len(la),A.shape[0]/2); c=np.full(len(la),A.shape[1]/2)
    for _ in range(8):
        f0=geo(S,r,c); fr=geo(S,r+50,c); fc=geo(S,r,c+50)
        J=np.stack([np.stack([(fr[0]-f0[0])/50,(fc[0]-f0[0])/50],-1),np.stack([(fr[1]-f0[1])/50,(fc[1]-f0[1])/50],-1)],-2)
        dl=np.stack([la-f0[0],lo-f0[1]],-1); st=np.linalg.solve(J,dl[...,None])[...,0]; r+=st[:,0]; c+=st[:,1]
    return r,c
def crop1m(S,r,c,half):
    A,m,mj,d,ls=S; res=m['res']; hy,hx=int(half/ls)+2,int(half/res)+2; r,c=int(round(r)),int(round(c))
    if r-hy<0 or c-hx<0 or r+hy>=A.shape[0] or c+hx>=A.shape[1]: return None
    w=A[r-hy:r+hy+1,c-hx:c+hx+1]
    if not np.isfinite(w).mean()>0.98: return None
    w=np.nan_to_num(w,nan=float(np.nanmedian(w))).astype(np.float32); n=2*half+1
    return cv2.resize(w,(int(round(w.shape[1]*res)),int(round(w.shape[0]*ls))),interpolation=cv2.INTER_AREA)[:n,:n] if True else None
def prep(a): return np.clip(np.log(np.maximum(cv2.GaussianBlur(hp(a,20),(0,0),0.8),0.05)),-0.25,0.25).astype(np.float32)
src={}
for k,x in enumerate(C):
    key=(x['fid'],x['tag'])
    if key not in src: src[key]=setup(*key)
    S=src[key]; t=crop1m(S,x['r'],x['c'],100); x['tmpl']=None if t is None else prep(t)
src=None; res_all={k:{} for k in range(len(C))}
for fid,tag in TG:
    S=setup(fid,tag); A,m,mj,d,ls=S; res=m['res']; j=np.load(f'../out/soft/darkinj_{fid}.npz')
    th=[np.nanquantile(j['v'],Q)+DV,np.nanquantile(j['br'],Q),np.nanquantile(j['tex'],Q)]
    la=np.array([x['lat'] for x in C]); lo=np.array([x['lon'] for x in C]); pr,pc=inv(S,la,lo); pr=pr+SH[0]/ls; pc=pc+SH[1]/res; n_in=0
    for k,x in enumerate(C):
        if x['fid']==fid or x['tmpl'] is None: continue
        W=crop1m(S,pr[k],pc[k],WIN)
        if W is None or W.shape[0]<2*WIN+1 or W.shape[1]<2*WIN+1: continue
        n_in+=1; Rm=cv2.matchTemplate(prep(W),x['tmpl'],cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(Rm)
        R2=Rm.copy(); R2[max(0,py-10):py+11,max(0,px-10):px+11]=-1; mx2=float(R2.max())
        dy,dx=py+100-WIN,px+100-WIN; tr,tc=pr[k]+dy/ls,pc[k]+dx/res; tr,tc=int(round(tr)),int(round(tc)); h=int(60/res)
        if tr-h<0 or tc-h<0 or tr+h>=A.shape[0] or tc+h>=A.shape[1]: continue
        Wn=A[tr-h:tr+h+1,tc-h:tc+h+1]; R=ratio_map(Wn,res); yy,xx,vv=minima(R,res,1.2); dd=np.hypot(yy-h,xx-h)*res; s=dd<=5
        if s.any():
            i=np.argmin(np.where(s,vv,9)); v=float(vv[i]); an,ar,br,tx=features(R,yy[i],xx[i],res,v)
            ok=bool(v<=th[0] and br<=th[1] and tx<=th[2] and an>=0.92 and ar<=30)
        else: v,an,ar,br,tx,ok=np.nan,np.nan,np.nan,np.nan,np.nan,False
        res_all[k][fid]=dict(tr=int(tr),tc=int(tc),ncc=round(mx,3),ncc2=round(mx2,3),off_m=[round(dy,1),round(dx,1)],v=round(v,3),br=round(br,3),tex=round(tx,3),passes=ok,vthr=round(th[0],3))
    print(f'{fid}: {n_in} candidates inside',flush=True)
out=[]
for k,x in enumerate(C):
    y={kk:vv for kk,vv in x.items() if kk!='tmpl'}; y['checks']=res_all[k]; out.append(y)
json.dump(out,open(OUT,'w'),indent=1)
