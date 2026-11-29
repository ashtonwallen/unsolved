"""Session 8: per-candidate before/after chips. Columns: 26 deg AM (albedo), 74 deg AM LROC (lighting like LO), LO2 2121_H2 and
2121_H3 (Nov 1966, pre-crash), LO5 5114_H3 (Aug 1967, one month after the crash). LO chips are locally re-registered to the
74 deg chip by NCC (+-25 m) of a 160 m template. usage: ball_lo3.py SIGN SCALE idx,idx out HALFM"""
import sys, json, numpy as np, cv2
SIGN,SC,IDX,OUT,H=sys.argv[1],sys.argv[2],[int(i) for i in sys.argv[3].split(',')],sys.argv[4],int(sys.argv[5])
C=json.load(open(f'out/ball/cands_{SIGN}.json'))[SC]
I={'26 AM':np.load('out/ball/M1463249421RC.npy'),'74 AM':np.load('out/ball/M1350627996LC_reg.npy')}
LO={p:np.load(f'out/ball/LO_{p}.npy') for p in ['2121_H2','2121_H3','5114_H3']}
def lnorm(a,s=10):
    a=np.nan_to_num(a,nan=np.nanmedian(a) if np.isfinite(a).any() else 0).astype(np.float32); m=cv2.GaussianBlur(a,(0,0),s); v=cv2.GaussianBlur(a*a,(0,0),s)-m*m; return (a-m)/np.sqrt(np.maximum(v,1e-6))
T=150
def tile(a,y,x,lab):
    ch=a[y-H:y+H+1,x-H:x+H+1]
    if ch.shape!=(2*H+1,2*H+1) or np.isnan(ch).mean()>0.3: z=np.zeros((T,T,3),np.uint8); cv2.putText(z,lab+' none',(2,11),0,0.34,(0,255,255),1); return z
    lo,hi=np.nanpercentile(ch,[1,99]); u=(np.clip((np.nan_to_num(ch,nan=lo)-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
    u=cv2.cvtColor(cv2.resize(u,(T,T),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); cv2.putText(u,lab,(2,11),0,0.34,(0,255,255),1); return u
rows=[]; res={}
for i in IDX:
    c=C[i]; y,x=c['y'],c['x']; ims=[tile(I['26 AM'],y,x,f"#{i} 26AM {c['dist_m']}m"),tile(I['74 AM'],y,x,'74 AM LROC')]; info={}
    ref=I['74 AM'][y-80:y+81,x-80:x+81]
    for p,L in LO.items():
        W=L[y-105:y+106,x-105:x+106]
        if np.isnan(W).mean()>0.2 or np.isnan(ref).mean()>0.2: ims.append(tile(L,y,x,p)); info[p]='n/a'; continue
        M=cv2.matchTemplate(lnorm(W),lnorm(ref),cv2.TM_CCOEFF_NORMED); _,mx,_,(px,py)=cv2.minMaxLoc(M); dy,dx=py-25,px-25
        ims.append(tile(L,y+dy,x+dx,f'{p[:7]} {p[-2:]} ncc{mx:.2f}')); info[p]=(round(mx,2),dy,dx)
    rows.append(np.hstack(ims)); res[i]=info; print(i,c['lat'],c['lon'],c['dist_m'],info)
cv2.imwrite(f'out/ball/{OUT}.png',np.vstack(rows))
